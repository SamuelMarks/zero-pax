"""Explicit domain types, configuration containers, and protocols for zero_pax."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

from ml_switcheroo_types import (
    SHARDING_LATTICE,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    ConvKernelLayout,
    Device,
    DeviceType,
    LogicalAxis,
    LogicalMesh,
    OpSchema,
    PartitionSpec,
    PyTreeNodeTypeclass,
    ShardingLatticeElem,
    SpatialLayout,
    StateParadigm,
    TreeDef,
)
from ml_switcheroo_types import DType as CompilerDType
from pydantic import BaseModel, ConfigDict, Field
from zero_jax import random as _jax_random
from zero_jax._types import PyTree as JaxPyTree
from zero_jax._types import TupleMappableDataclassProtocol
from zero_jax.numpy import ndarray as JaxArray

from zero_pax import _tensor_ops as _ops
from zero_pax._errors import ConfigInstantiationDomainFault, raise_pax_domain_error
from zero_pax._tensor_ops import Tensor, TensorOrScalar

T_co = TypeVar("T_co", covariant=True)

DType: TypeAlias = str | CompilerDType | None
AxisType: TypeAlias = int | tuple[int, ...] | None
Shape: TypeAlias = tuple[int, ...] | Sequence[int]
PaddingTuple: TypeAlias = tuple[tuple[int, int], ...]
RNNState: TypeAlias = Tensor | tuple[Tensor, Tensor]
QuantizerOutput: TypeAlias = tuple[Tensor, Tensor, dict[str, Tensor | float]]
PoolingOutput: TypeAlias = tuple[Tensor, Tensor | None]
LayerOutput: TypeAlias = Tensor | PoolingOutput | RNNState | QuantizerOutput
SplitDimsMapping: TypeAlias = Sequence[str | Sequence[str] | None] | None
ActivationType: TypeAlias = (
    Literal["NONE", "RELU", "LEAKY_RELU", "SIGMOID", "TANH", "GELU", "SWISH", "SILU"] | str
)
ConfigParamValue: TypeAlias = (
    TensorOrScalar | BaseModel | str | int | float | bool | Sequence[int] | Sequence[str] | None
)


@runtime_checkable
class CallableLayerProtocol(Protocol):
    """Protocol representing any callable layer accepting tensor inputs."""

    def __call__(
        self,
        inputs: TensorOrScalar,
        /,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> TensorOrScalar:
        """Apply the layer transformation to `inputs`.

        Args:
            inputs: Input tensor or array.
            *args: Additional positional tensor or scalar arguments.
            **kwargs: Additional keyword tensor or scalar arguments.

        Returns:
            Transformed output `Tensor` or tensor-like value.
        """


@runtime_checkable
class StrictCallableLayerProtocol(Protocol):
    """Protocol representing a resolved layer returning a `Tensor`."""

    def __call__(
        self,
        inputs: TensorOrScalar,
        /,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Apply the layer transformation to `inputs` and return a `Tensor`.

        Args:
            inputs: Input tensor or array.
            *args: Additional positional tensor or scalar arguments.
            **kwargs: Additional keyword tensor or scalar arguments.

        Returns:
            Transformed output `Tensor`.
        """


CallableLayer: TypeAlias = (
    CallableLayerProtocol
    | Callable[[TensorOrScalar], TensorOrScalar]
    | Callable[[TensorOrScalar, TensorOrScalar], TensorOrScalar]
)


class BaseParameter:
    """Container holding a trainable or non-trainable parameter value.

    Attributes:
        value: Numeric or tensor parameter value.
    """

    def __init__(self, value: TensorOrScalar = 0.0) -> None:
        """Initialize the `BaseParameter` with `value`.

        Args:
            value: Initial parameter value.
        """
        self.value: Tensor = _ops.asarray(value)

    def __call__(self) -> Tensor:
        """Return the underlying parameter value.

        Returns:
            Stored parameter `Tensor`.
        """
        return self.value

    def to_tuple(self) -> tuple[tuple[JaxPyTree, ...], tuple[str, ...]]:
        """Serialize this parameter into `(field_values, field_names)` for `zero_jax` PyTree traversal.

        Returns:
            Pair `((jax_array_value,), ('value',))` satisfying `TupleMappableDataclassProtocol`.
        """
        return ((self.value.to_jax(),), ("value",))

    @classmethod
    def from_tuple(
        cls,
        args: tuple[tuple[JaxPyTree, ...], tuple[str, ...]],
    ) -> TupleMappableDataclassProtocol:
        """Reconstruct a `BaseParameter` from `(field_values, field_names)` PyTree leaves.

        Args:
            args: Pair `(field_values, field_names)` produced by `to_tuple` or `tree_map`.

        Returns:
            Reconstructed `BaseParameter` instance.
        """
        values, _ = args
        if not values:
            return cls(0.0)
        leaf = values[0]
        if isinstance(leaf, JaxArray):
            return cls(Tensor.from_jax(leaf))
        if isinstance(leaf, (int, float, bool)):
            return cls(leaf)
        return cls(0.0)


class WeightInit(BaseModel):
    """Configuration model for parameter weight initialization strategies.

    Attributes:
        method: Initialization distribution or scheme ('xavier', 'constant', 'zeros', 'ones',
            'uniform', 'normal', 'gaussian', 'glorot_uniform', 'glorot_normal',
            'kaiming_uniform', 'kaiming_normal').
        scale: Scaling factor applied to the initialized weights.
        seed: Optional deterministic seed offset.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    method: str = "xavier"
    scale: float = 1.0
    seed: int | None = None

    def init_tensor(
        self,
        shape: Sequence[int],
        dtype: DType = None,
        prng_key: JaxArray | None = None,
    ) -> Tensor:
        """Create a deterministic tensor of `shape` according to this initialization strategy.

        Uses `zero_jax.random` key fold-in when `prng_key` is provided and low-discrepancy
        Weyl sequences on `(0, 1)` with Box-Muller Gaussian transforms so that mean and
        variance match the theoretical initialization distribution.

        Args:
            shape: Target tensor dimensions.
            dtype: Optional compiler data type or string name for the initialized tensor.
            prng_key: Optional `zero_jax` PRNG key array of shape `(2,)` for key-seeded init.

        Returns:
            Initialized `Tensor` with shape `tuple(shape)`.
        """
        with _ops.eager_execution_scope():
            dims = tuple(int(d) for d in shape)
            compiler_dtype = _ops.resolve_dtype(dtype)
            method_lower = self.method.lower()
            if method_lower == "zeros":
                return _ops.zeros(dims, dtype=compiler_dtype)
            if method_lower == "ones":
                return _ops.ones(dims, dtype=compiler_dtype) * self.scale
            if method_lower == "constant":
                return _ops.full(dims, self.scale, dtype=compiler_dtype)
            if self.scale == 0.0:
                return _ops.zeros(dims, dtype=compiler_dtype)

            total_elems = 1
            for d in dims:
                total_elems *= max(1, d)

            fan_in = float(dims[0]) if len(dims) >= 1 else 1.0
            fan_out = float(dims[-1]) if len(dims) >= 2 else fan_in

            base_seed = self.seed if self.seed is not None else 0
            if prng_key is not None:
                folded = Tensor.from_jax(_jax_random.fold_in(prng_key, base_seed))
                k0, k1 = int(folded.flat_data[0]), int(folded.flat_data[1])
                seed_offset = float(abs(k0 * 31 + k1) % 997)
            else:
                seed_offset = float(base_seed % 997)
            indices = _ops.arange(1, total_elems + 1, dtype=compiler_dtype) + seed_offset
            u1_raw = indices * 0.6180339887498949 + 0.123456789
            u1 = u1_raw - _ops.floor(u1_raw)
            u2_raw = indices * 0.7548776662466927 + 0.567891234
            u2 = u2_raw - _ops.floor(u2_raw)

            if method_lower == "orthogonal":
                u1_safe = _ops.clip(u1, 1e-7, 1.0 - 1e-7)
                z_norm = _ops.sqrt(-2.0 * _ops.log(u1_safe)) * _ops.cos(2.0 * math.pi * u2)
                rows = max(1, dims[0]) if len(dims) >= 1 else 1
                cols = max(1, total_elems // rows)
                raw_vals = [float(z_norm[i]) for i in range(total_elems)]
                transpose_mat = rows < cols
                m_rows = cols if transpose_mat else rows
                m_cols = rows if transpose_mat else cols
                basis: list[list[float]] = []
                for c_idx in range(m_cols):
                    vec = [raw_vals[c_idx * m_rows + r_idx] for r_idx in range(m_rows)]
                    for prev in basis:
                        dot_val = sum(v * p for v, p in zip(vec, prev, strict=True))
                        vec = [v - dot_val * p for v, p in zip(vec, prev, strict=True)]
                    norm_val = max(math.sqrt(sum(v * v for v in vec)), 1e-12)
                    vec = [v / norm_val for v in vec]
                    basis.append(vec)
                ortho_flat: list[float] = [
                    (basis[r_idx][c_idx] if transpose_mat else basis[c_idx][r_idx]) * self.scale
                    for r_idx in range(rows)
                    for c_idx in range(cols)
                ]
                return _ops.reshape(_ops.asarray(ortho_flat, dtype=compiler_dtype), dims)

            if method_lower in ("uniform", "glorot_uniform", "xavier_uniform", "kaiming_uniform"):
                denom = (
                    (fan_in + fan_out)
                    if "glorot" in method_lower or "xavier" in method_lower
                    else (2.0 * fan_in)
                )
                limit = (
                    self.scale * math.sqrt(6.0 / max(1.0, denom))
                    if method_lower != "uniform"
                    else self.scale
                )
                flat = (2.0 * u1 - 1.0) * limit
            elif method_lower in ("normal", "gaussian", "glorot_normal", "kaiming_normal"):
                denom = (
                    (fan_in + fan_out)
                    if "glorot" in method_lower
                    else (fan_in if "kaiming" in method_lower else 2.0)
                )
                std = (
                    self.scale * math.sqrt(2.0 / max(1.0, denom))
                    if method_lower not in ("normal", "gaussian")
                    else self.scale
                )
                u1_safe = _ops.clip(u1, 1e-7, 1.0 - 1e-7)
                z_norm = _ops.sqrt(-2.0 * _ops.log(u1_safe)) * _ops.cos(2.0 * math.pi * u2)
                flat = z_norm * std
            else:
                limit = self.scale * math.sqrt(6.0 / max(1.0, fan_in + fan_out))
                flat = (2.0 * u1 - 1.0) * limit

            return _ops.reshape(flat, dims)


class WeightSharding(BaseModel):
    """Configuration model for SPMD weight sharding annotations.

    Attributes:
        wt: Sharding axis specification for layer weights.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    wt: SplitDimsMapping = None


class ActivationSharding(BaseModel):
    """Configuration model for SPMD activation sharding annotations.

    Attributes:
        out: Sharding axis specification for layer output activations.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    out: SplitDimsMapping = None


class DecoderHParams(BaseModel):
    """Configuration model for sequence and language model decoding hyperparameters.

    Attributes:
        seqlen: Maximum decoding sequence length.
        min_prefix_len: Minimum prefix length before generation.
        eos_id: End-of-sequence token ID.
        max_decode_steps: Optional maximum number of decode steps.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    seqlen: int = 0
    min_prefix_len: int = 0
    eos_id: int = 0
    max_decode_steps: int | None = None


def _deep_clone_param(val: ConfigParamValue) -> ConfigParamValue:
    """Recursively deep-clone a `ConfigParamValue` container or model.

    Args:
        val: Configuration parameter value to clone.

    Returns:
        Deep-cloned configuration parameter value.
    """
    if isinstance(val, PaxConfig):
        return val.clone()
    if isinstance(val, Tensor):
        return val.copy()
    if isinstance(val, BaseModel):
        return val.model_copy(deep=True)
    if isinstance(val, list):
        return list(val)
    if isinstance(val, tuple):
        return tuple(val)
    if isinstance(val, dict):
        return dict(val)
    return val


class PaxConfig(BaseModel, Generic[T_co]):
    """Generic configuration container emulating `pax_fiddle.Config`.

    Attributes:
        cls: Optional target class or callable factory for instantiation.
        params: Optional dictionary of keyword arguments passed to `cls` on instantiation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cls: type[T_co] | None = None
    params: dict[str, ConfigParamValue] = Field(default_factory=dict)

    def set(self, **kwargs: ConfigParamValue) -> PaxConfig[T_co]:
        """Update configuration parameters in-place and return `self`.

        Args:
            **kwargs: Parameter key-value pairs to store in `self.params`.

        Returns:
            Updated `PaxConfig` instance (`self`).
        """
        self.params.update(kwargs)
        return self

    def clone(self) -> PaxConfig[T_co]:
        """Return an isolated deep copy of this `PaxConfig` template.

        Returns:
            Cloned `PaxConfig` instance with recursively copied `params`.
        """
        cloned_params: dict[str, ConfigParamValue] = {
            k: _deep_clone_param(v) for k, v in self.params.items()
        }
        return PaxConfig(cls=self.cls, params=cloned_params)

    def instantiate(self) -> T_co:
        """Instantiate the configured `cls` with `self.params`.

        Returns:
            Constructed instance of `cls`.
        """
        if self.cls is None:
            raise_pax_domain_error(
                ConfigInstantiationDomainFault(
                    config_desc=repr(self.params),
                    detail="Cannot instantiate PaxConfig when cls is None.",
                )
            )
        return self.cls(**self.params)


__all__ = [
    "ActivationSharding",
    "ActivationType",
    "AxisType",
    "BaseParameter",
    "CallableLayer",
    "CallableLayerProtocol",
    "CompilerDType",
    "ConfigParamValue",
    "ConvKernelLayout",
    "DType",
    "DecoderHParams",
    "Device",
    "DeviceType",
    "LayerOutput",
    "LogicalAxis",
    "LogicalMesh",
    "OpSchema",
    "PaddingTuple",
    "PartitionSpec",
    "PaxConfig",
    "PoolingOutput",
    "PyTreeNodeTypeclass",
    "QuantizerOutput",
    "RNNState",
    "SHARDING_LATTICE",
    "Shape",
    "ShardingLatticeElem",
    "SpatialLayout",
    "SplitDimsMapping",
    "StateParadigm",
    "StrictCallableLayerProtocol",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "Tensor",
    "TensorOrScalar",
    "TreeDef",
    "WeightInit",
    "WeightSharding",
]
