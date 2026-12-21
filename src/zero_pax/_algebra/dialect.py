"""ml-switcheroo-compiler v0.0.7 FrontendDialectContract, Tier-0 layout/paradigm witnesses, and BasePraxisLayer functionalization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    TensorTree,
    compose_checked_iso,
    invert_checked_iso,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_compiler.ops import split as _compiler_split
from ml_switcheroo_compiler.ops.random_stateless import (
    stateless_split as _stateless_split,
)
from ml_switcheroo_types import (
    Codec,
    CodecError,
    ConvKernelLayout,
    Device,
    DeviceType,
    DType,
    Eq,
    Err,
    NonEmpty,
    Ok,
    OpSchema,
    PyTreeNodeTypeclass,
    Result,
    SpatialLayout,
    StateParadigm,
    TreeDef,
    Validation,
)
from zero_jax import Device as JaxDevice
from zero_jax._algebra.dialect import ZERO_JAX_TENSOR_ISO
from zero_jax.numpy import ndarray as JaxArray

from zero_pax._errors import (
    LayerParameterDomainFault,
    ShapeBroadcastDomainFault,
    raise_pax_domain_error,
)
from zero_pax._tensor_core import Tensor, eager_execution_scope
from zero_pax._tensor_core import reshape as _pax_reshape
from zero_pax.praxis.base import BasePraxisLayer, capture_functional_buffer_updates
from zero_pax.praxis.layers.linear_pooling import MLPBlock
from zero_pax.types import BaseParameter, WeightInit

CompilerDType = DType

_CANONICAL_PAX_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}


@dataclass(frozen=True, slots=True)
class PurePaxLayerModule:
    """Pure functional PyTree module representation witnessing `StateParadigm.PURE_PYTREE`.

    Attributes:
        params: Arbitrary nested `TensorTree` of trainable Praxis parameter tensors.
        buffers: Arbitrary nested `TensorTree` of non-trainable Praxis state buffers.
        forward_fn: Pure forward transition function `(params, buffers, inputs) -> Result[..., (out, new_buffers)]`.
    """

    params: TensorTree
    buffers: TensorTree
    forward_fn: PureForwardFn


PaxModuleLike: TypeAlias = PurePaxLayerModule | BasePraxisLayer


def jax_array_to_compiler_tensor(arr: JaxArray) -> CompilerTensor:
    """Convert a `zero_jax.numpy.ndarray` (`JaxArray`) to a `ml_switcheroo_compiler.Tensor` with zero copies.

    Args:
        arr: Source `zero_jax` array instance.

    Returns:
        Underlying compiler `Tensor` preserving any active `ProxyTensor` tracing handle.
    """
    return ensure_tensor(arr._tensor)


def _pax_tensor_to_compiler_tensor(
    tensor: Tensor,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Unwrap `zero_pax.Tensor._compiler_tensor` in O(1) with zero `.tolist()` copies.

    Args:
        tensor: Frontend `zero_pax.Tensor` instance.

    Returns:
        `Ok(CompilerTensor)` preserving any `ProxyTensor` handle, or `Err(InvariantViolationFault)`.
    """
    dt_val = tensor.dtype.value
    if dt_val not in _CANONICAL_PAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.tensor_iso",
                invariant="supported_numeric_dtype",
                context=f"Unsupported zero_pax.Tensor dtype for compiler conversion: {dt_val!r}",
            )
        )
    return Ok(tensor._compiler_tensor)


def _compiler_tensor_to_pax_tensor(
    tensor: CompilerTensor,
) -> Result[CompilerDomainError, Tensor]:
    """Wrap a canonical `ml_switcheroo_compiler.Tensor` in `zero_pax.Tensor` with zero `.tolist()` copies.

    Args:
        tensor: Compiler `Tensor` instance.

    Returns:
        `Ok(Tensor)` preserving any `ProxyTensor` handle, or `Err(InvariantViolationFault)`.
    """
    dt_val = tensor.dtype.value
    if dt_val not in _CANONICAL_PAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.tensor_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for zero_pax.Tensor projection",
            )
        )
    return Ok(Tensor.from_compiler_tensor(tensor))


ZERO_PAX_TENSOR_ISO: CheckedIso[Tensor, CompilerTensor] = CheckedIso(
    to_target=_pax_tensor_to_compiler_tensor,
    from_target=_compiler_tensor_to_pax_tensor,
)

ZERO_PAX_JAX_ARRAY_ISO: CheckedIso[Tensor, JaxArray] = compose_checked_iso(
    ZERO_PAX_TENSOR_ISO,
    invert_checked_iso(ZERO_JAX_TENSOR_ISO),
)


def _encode_pax_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical `zero_pax` dtype name string into `CompilerDType`.

    Args:
        dtype_name: Canonical lowercase dtype name (e.g. `'float32'`).

    Returns:
        Corresponding compiler `DType` enum member.
    """
    normalized = dtype_name.strip().lower().removeprefix("dtype.")
    return _CANONICAL_PAX_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_pax_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a `CompilerDType` wire enum into a canonical `zero_pax` dtype string.

    Args:
        wire_dtype: Compiler `DType` enum value.

    Returns:
        `Ok` canonical dtype string or `Err(CodecError)`.
    """
    if wire_dtype.value not in _CANONICAL_PAX_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported Pax numeric DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported Pax dtype {wire_dtype.value!r}",
            )
        )
    return Ok(str(wire_dtype.value))


ZERO_PAX_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_pax_dtype,
    decode=_decode_pax_dtype,
)


def _encode_pax_device(dev: JaxDevice) -> CompilerDevice:
    """Encode a `zero_jax.Device` into a `ml_switcheroo_compiler.core.device.Device`.

    Args:
        dev: Frontend `zero_jax.Device` instance.

    Returns:
        Canonical compiler `Device`.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_pax_device(wire_dev: CompilerDevice) -> Result[CodecError, JaxDevice]:
    """Decode a `ml_switcheroo_compiler.core.device.Device` into a `zero_jax.Device`.

    Args:
        wire_dev: Compiler `Device` instance.

    Returns:
        `Ok(JaxDevice)` or `Err(CodecError)` if ordinal is negative.
    """
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    return Ok(JaxDevice(platform=wire_dev.type, id=wire_dev.index))


ZERO_PAX_DEVICE_CODEC: Codec[CompilerDevice, JaxDevice] = Codec(
    encode=_encode_pax_device,
    decode=_decode_pax_device,
)


def _split_prng_key(
    key: JaxArray,
    num: int,
) -> Result[CompilerDomainError, tuple[JaxArray, ...]]:
    """Deterministically split a `zero_jax` PRNG key into `num` `(2,)` subkeys via compiler ops.

    Args:
        key: Frontend PRNG key `JaxArray` of shape `(2,)`.
        num: Positive number of subkeys to derive.

    Returns:
        `Ok` tuple of `num` subkey arrays of shape `(2,)` or `Err(InvariantViolationFault)`.
    """
    if num <= 0 or key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.rng_discipline",
                invariant="valid_prng_split_request",
                context=f"Expected key.shape == (2,) and num >= 1, got shape={key.shape}, num={num}",
            )
        )
    key_tensor = jax_array_to_compiler_tensor(key)
    split_t = ensure_tensor(_stateless_split(key_tensor, num))
    raw_parts = _compiler_split(split_t, num, axis=0)
    subkeys: list[JaxArray] = []
    for part in raw_parts:
        sub_pax = _pax_reshape(Tensor.from_compiler_tensor(ensure_tensor(part)), (2,))
        subkeys.append(JaxArray(sub_pax.to_compiler_tensor()))
    return Ok(tuple(subkeys))


def _prng_to_canonical_seed(key: JaxArray) -> Result[CompilerDomainError, CompilerTensor]:
    """Convert a `zero_jax` PRNG key `JaxArray` of shape `(2,)` into a canonical seed `Tensor`.

    Args:
        key: Frontend PRNG key `JaxArray`.

    Returns:
        `Ok` canonical seed `CompilerTensor` or `Err(InvariantViolationFault)`.
    """
    if key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.rng_discipline",
                invariant="prng_key_shape_2",
                context=f"Expected PRNG key shape (2,), got {key.shape}",
            )
        )
    return Ok(jax_array_to_compiler_tensor(key))


def _prng_from_canonical_seed(
    seed_tensor: CompilerTensor,
) -> Result[CompilerDomainError, JaxArray]:
    """Reconstruct a `zero_jax` PRNG key `JaxArray` from a canonical seed `Tensor` of shape `(2,)`.

    Args:
        seed_tensor: Canonical 2-element seed `CompilerTensor`.

    Returns:
        `Ok` reconstructed PRNG key or `Err(InvariantViolationFault)`.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    return Ok(JaxArray(seed_tensor))


ZERO_PAX_RNG_WITNESS: RNGDisciplineWitness[JaxArray] = RNGDisciplineWitness(
    split_key=_split_prng_key,
    to_canonical_seed=_prng_to_canonical_seed,
    from_canonical_seed=_prng_from_canonical_seed,
)


def _validate_isomorphic_tensor_tree(
    candidate: TensorTree,
    template: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, TensorTree]:
    """Recursively validate that `candidate` is a `TensorTree` structurally isomorphic to `template`.

    Args:
        candidate: Candidate `TensorTree` supplied to `pure_forward` or `reconstruct`.
        template: Reference `TensorTree` defining expected nested hierarchy.
        subsystem: Diagnostic subsystem label.

    Returns:
        `Ok` validated `TensorTree` copy or `Err(InvariantViolationFault)`.
    """
    if isinstance(template, CompilerTensor):
        if not isinstance(candidate, CompilerTensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context="Expected CompilerTensor leaf matching template TensorTree",
                )
            )
        return Ok(candidate)
    if isinstance(template, Mapping):
        if not isinstance(candidate, Mapping) or set(candidate.keys()) != set(template.keys()):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_isomorphic_mapping_tree",
                    context="Candidate TensorTree mapping keys do not match template keys",
                )
            )
        out_map: dict[str, TensorTree] = {}
        for key in sorted(template.keys()):
            sub_res = _validate_isomorphic_tensor_tree(candidate[key], template[key], subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_map[str(key)] = sub_res.value
        return Ok(out_map)
    seq_items: list[TensorTree] = []
    if not isinstance(candidate, (list, tuple)) or len(candidate) != len(template):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_isomorphic_sequence_tree",
                context="Candidate TensorTree sequence arity does not match template",
            )
        )
    for cand_item, tmpl_item in zip(candidate, template, strict=True):
        sub_res = _validate_isomorphic_tensor_tree(cand_item, tmpl_item, subsystem)
        if isinstance(sub_res, Err):
            return sub_res
        seq_items.append(sub_res.value)
    return Ok(tuple(seq_items) if isinstance(template, tuple) else seq_items)


def _extract_praxis_layer_trees(
    layer: BasePraxisLayer,
) -> tuple[dict[str, TensorTree], dict[str, TensorTree]]:
    """Recursively extract nested `(trainable_params, non_trainable_buffers)` `TensorTree`s from `layer`.

    Args:
        layer: Root or child `BasePraxisLayer` instance.

    Returns:
        Pair `(trainable_params_tree, non_trainable_buffers_tree)` with `CompilerTensor` leaves.
    """
    layer._ensure_setup()
    params_tree: dict[str, TensorTree] = {}
    buffers_tree: dict[str, TensorTree] = {}
    child_prefixes: list[str] = []

    for sub_name, sub_layer in sorted(layer.sublayers.items()):
        if isinstance(sub_layer, BasePraxisLayer):
            child_prefixes.append(f"{sub_name}/")
            sub_p, sub_b = _extract_praxis_layer_trees(sub_layer)
            if sub_p:
                params_tree[sub_name] = sub_p
            if sub_b:
                buffers_tree[sub_name] = sub_b

    for name, param in sorted(layer.params.items()):
        if any(name.startswith(cp) for cp in child_prefixes):
            continue
        params_tree[name] = param().to_compiler_tensor()

    for b_name, buf in sorted(layer.non_trainable_buffers.items()):
        if any(b_name.startswith(cp) for cp in child_prefixes):
            continue
        buffers_tree[b_name] = buf().to_compiler_tensor()

    return params_tree, buffers_tree


def _snapshot_praxis_hierarchy(
    layer: BasePraxisLayer,
) -> list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]]:
    """Snapshot `params` and `non_trainable_buffers` across `layer` and all nested sublayers.

    Args:
        layer: Root `BasePraxisLayer` hierarchy.

    Returns:
        List of `(node, saved_params, saved_buffers)` records.
    """
    saved: list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]] = [
        (layer, dict(layer.params), dict(layer.non_trainable_buffers))
    ]
    for sub in layer.sublayers.values():
        if isinstance(sub, BasePraxisLayer):
            saved.extend(_snapshot_praxis_hierarchy(sub))
    return saved


def _restore_praxis_hierarchy(
    saved: list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]],
) -> None:
    """Restore snapshotted `params` and `non_trainable_buffers` across a `BasePraxisLayer` hierarchy.

    Args:
        saved: Snapshot list produced by `_snapshot_praxis_hierarchy`.
    """
    for node, p_map, b_map in saved:
        node.params = p_map
        node.non_trainable_buffers = b_map


def _relink_praxis_parents(layer: BasePraxisLayer) -> None:
    """Re-link `parent` references across deep-copied `BasePraxisLayer` hierarchies.

    Args:
        layer: Cloned root `BasePraxisLayer` instance.
    """
    for sub_name, sub_layer in layer.sublayers.items():
        if isinstance(sub_layer, BasePraxisLayer):
            sub_layer.parent = layer
            sub_layer.name = sub_layer.name or sub_name
            _relink_praxis_parents(sub_layer)


def _bind_praxis_layer_trees(
    layer: BasePraxisLayer,
    params_tree: Mapping[str, TensorTree],
    buffers_tree: Mapping[str, TensorTree],
) -> None:
    """Bind nested `CompilerTensor` parameter and buffer trees onto `layer` with zero copies.

    Args:
        layer: Target `BasePraxisLayer` node.
        params_tree: Nested trainable parameter mapping for `layer`.
        buffers_tree: Nested non-trainable buffer mapping for `layer`.
    """
    layer.params = {}
    layer.non_trainable_buffers = {}
    for sub_name, sub_layer in sorted(layer.sublayers.items()):
        if isinstance(sub_layer, BasePraxisLayer):
            sub_p_raw = params_tree.get(sub_name, {})
            sub_b_raw = buffers_tree.get(sub_name, {})
            sub_p_map: Mapping[str, TensorTree] = (
                sub_p_raw if isinstance(sub_p_raw, Mapping) else {}
            )
            sub_b_map: Mapping[str, TensorTree] = (
                sub_b_raw if isinstance(sub_b_raw, Mapping) else {}
            )
            _bind_praxis_layer_trees(sub_layer, sub_p_map, sub_b_map)

    for key, val in params_tree.items():
        if isinstance(val, CompilerTensor):
            layer.register_parameter(key, Tensor.from_compiler_tensor(val))

    for b_key, b_val in buffers_tree.items():
        if isinstance(b_val, CompilerTensor):
            layer.register_buffer(b_key, Tensor.from_compiler_tensor(b_val))


def _collect_updated_buffers_tree(
    layer: BasePraxisLayer,
    buffers_tree: Mapping[str, TensorTree],
    sink: Mapping[int, Mapping[str, Tensor]],
) -> dict[str, TensorTree]:
    """Build the functionally updated `non_trainable_buffers` tree from captured `update_buffer` entries.

    Args:
        layer: Root or child `BasePraxisLayer` node.
        buffers_tree: Input buffer `TensorTree` mapping for `layer`.
        sink: Functional buffer update sink captured during `pure_forward`.

    Returns:
        Updated nested buffer `TensorTree` preserving structure and unchanged leaves.
    """
    updated: dict[str, TensorTree] = {}
    own_updates = sink.get(id(layer), {})
    for b_key, b_val in sorted(buffers_tree.items()):
        if isinstance(b_val, CompilerTensor):
            updated[b_key] = (
                own_updates[b_key].to_compiler_tensor() if b_key in own_updates else b_val
            )
        else:
            sub_layer = layer.sublayers.get(b_key)
            updated[b_key] = (
                _collect_updated_buffers_tree(sub_layer, b_val, sink)
                if (isinstance(b_val, Mapping) and isinstance(sub_layer, BasePraxisLayer))
                else b_val
            )
    return updated


def _functionalize_praxis_layer(
    layer: BasePraxisLayer,
) -> Result[CompilerDomainError, FunctionalizedModule[PaxModuleLike]]:
    """Decompose a stateful `BasePraxisLayer` hierarchy into a pure `FunctionalizedModule`.

    Args:
        layer: Root `BasePraxisLayer` hierarchy (`ZeroPaxMLP`, `ZeroPaxCNN`, `ZeroPaxNanoGPT`, etc.).

    Returns:
        `Ok(FunctionalizedModule)` with nested `trainable_params` and `non_trainable_buffers`.
    """
    template_params, template_buffers = _extract_praxis_layer_trees(layer)

    def _pure_forward(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute `layer` purely on `(params_tree, buffers_tree, inputs)` without mutating `layer`.

        Args:
            params_tree: Nested trainable parameter `TensorTree` (eager or `ProxyTensor` leaves).
            buffers_tree: Nested non-trainable buffer `TensorTree` (eager or `ProxyTensor` leaves).
            inputs: Tuple of positional input `CompilerTensor`s.

        Returns:
            `Ok((output_tensor_tree, updated_buffers_tree))` or `Err(CompilerDomainError)`.
        """
        p_res = _validate_isomorphic_tensor_tree(
            params_tree,
            template_params,
            "zero_pax.functionalize.praxis.params",
        )
        if isinstance(p_res, Err):
            return p_res
        b_res = _validate_isomorphic_tensor_tree(
            buffers_tree,
            template_buffers,
            "zero_pax.functionalize.praxis.buffers",
        )
        if isinstance(b_res, Err):
            return b_res
        if not inputs:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_pax.functionalize.praxis",
                    invariant="non_empty_inputs",
                    context="Expected at least one input CompilerTensor for BasePraxisLayer forward",
                )
            )
        p_map: Mapping[str, TensorTree] = p_res.value if isinstance(p_res.value, Mapping) else {}
        b_map: Mapping[str, TensorTree] = b_res.value if isinstance(b_res.value, Mapping) else {}
        pax_inputs = tuple(Tensor.from_compiler_tensor(inp) for inp in inputs)

        saved = _snapshot_praxis_hierarchy(layer)
        try:
            _bind_praxis_layer_trees(layer, p_map, b_map)
            with capture_functional_buffer_updates() as sink:
                out_pax = layer(pax_inputs[0], *pax_inputs[1:])
                new_buffers = _collect_updated_buffers_tree(layer, b_map, sink)
            return Ok((out_pax.to_compiler_tensor(), new_buffers))
        finally:
            _restore_praxis_hierarchy(saved)

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PaxModuleLike]:
        """Reconstruct a cloned `BasePraxisLayer` hierarchy bound to `(params_tree, buffers_tree)`.

        Args:
            params_tree: Updated nested trainable parameter `TensorTree`.
            buffers_tree: Updated nested non-trainable buffer `TensorTree`.

        Returns:
            `Ok(cloned_layer)` or `Err(InvariantViolationFault)`.
        """
        p_res = _validate_isomorphic_tensor_tree(
            params_tree,
            template_params,
            "zero_pax.functionalize.praxis.params",
        )
        if isinstance(p_res, Err):
            return p_res
        b_res = _validate_isomorphic_tensor_tree(
            buffers_tree,
            template_buffers,
            "zero_pax.functionalize.praxis.buffers",
        )
        if isinstance(b_res, Err):
            return b_res
        cloned = layer.model_copy(deep=True)
        cloned.parent = None
        _relink_praxis_parents(cloned)
        p_map: Mapping[str, TensorTree] = p_res.value if isinstance(p_res.value, Mapping) else {}
        b_map: Mapping[str, TensorTree] = b_res.value if isinstance(b_res.value, Mapping) else {}
        _bind_praxis_layer_trees(cloned, p_map, b_map)
        return Ok(cloned)

    return Ok(
        FunctionalizedModule(
            trainable_params=template_params,
            non_trainable_buffers=template_buffers,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


def functionalize_pax_module(
    module: PaxModuleLike,
) -> Result[CompilerDomainError, FunctionalizedModule[PaxModuleLike]]:
    """Decompose a `BasePraxisLayer` hierarchy or `PurePaxLayerModule` into a `FunctionalizedModule`.

    Args:
        module: `BasePraxisLayer` hierarchy or `PurePaxLayerModule` instance.

    Returns:
        `Ok` functionalized module witness supporting arbitrary nested `TensorTree`s.
    """
    if isinstance(module, BasePraxisLayer):
        return _functionalize_praxis_layer(module)

    def _reconstruct_pure(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PaxModuleLike]:
        """Reconstruct `PurePaxLayerModule` from updated nested parameter and buffer trees.

        Args:
            params_tree: Reconstructed trainable parameter tree.
            buffers_tree: Reconstructed non-trainable Praxis state buffer tree.

        Returns:
            `Ok` rebuilt `PurePaxLayerModule` or `Err(InvariantViolationFault)`.
        """
        params_res = _validate_isomorphic_tensor_tree(
            params_tree,
            module.params,
            "zero_pax.functionalize.params",
        )
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _validate_isomorphic_tensor_tree(
            buffers_tree,
            module.buffers,
            "zero_pax.functionalize.buffers",
        )
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            PurePaxLayerModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=module.params,
            non_trainable_buffers=module.buffers,
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct_pure,
        )
    )


def _pax_tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two `zero_pax.Tensor` instances by shape, dtype, and element values.

    Args:
        lhs: First `zero_pax.Tensor`.
        rhs: Second `zero_pax.Tensor`.

    Returns:
        True when shape, dtype, and element values match.
    """
    return bool(
        lhs.shape == rhs.shape and lhs.dtype == rhs.dtype and lhs.flat_data == rhs.flat_data
    )


def _compiler_tensors_equal(lhs: CompilerTensor, rhs: CompilerTensor) -> bool:
    """Compare two `ml_switcheroo_compiler.Tensor` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        True when shape, dtype, and element values are identical.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and JaxArray(lhs).tolist() == JaxArray(rhs).tolist()
    )


def _jax_arrays_equal(lhs: JaxArray, rhs: JaxArray) -> bool:
    """Compare two `JaxArray` instances by shape, dtype, and eager values.

    Args:
        lhs: First `JaxArray`.
        rhs: Second `JaxArray`.

    Returns:
        True when shape, dtype, and element values match.
    """
    return bool(
        lhs.shape == rhs.shape and str(lhs.dtype) == str(rhs.dtype) and lhs.tolist() == rhs.tolist()
    )


ZERO_PAX_TENSOR_EQ: Eq[Tensor] = Eq(eq=_pax_tensors_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[CompilerTensor] = Eq(eq=_compiler_tensors_equal)
ZERO_PAX_JAX_ARRAY_EQ: Eq[JaxArray] = Eq(eq=_jax_arrays_equal)
ZERO_PAX_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_PAX_DEVICE_EQ: Eq[JaxDevice] = Eq(eq=lambda a, b: a.platform == b.platform and a.id == b.id)

ZERO_PAX_EQUALITY_WITNESSES: DialectEqualityWitnesses[Tensor, str, JaxDevice, JaxArray] = (
    DialectEqualityWitnesses(
        frontend_tensor_eq=ZERO_PAX_TENSOR_EQ,
        compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
        dtype_eq=ZERO_PAX_DTYPE_STR_EQ,
        device_eq=ZERO_PAX_DEVICE_EQ,
        rng_eq=ZERO_PAX_JAX_ARRAY_EQ,
    )
)

ZERO_PAX_CONV_KERNEL_LAYOUT: ConvKernelLayout = ConvKernelLayout.HWIO
ZERO_PAX_SPATIAL_LAYOUT: SpatialLayout = SpatialLayout.NHWC
ZERO_PAX_STATE_PARADIGM: StateParadigm = StateParadigm.PURE_PYTREE

ZERO_PAX_DIALECT_CONTRACT: FrontendDialectContract[
    Tensor, str, JaxDevice, PaxModuleLike, JaxArray
] = FrontendDialectContract(
    dialect_name="zero_pax",
    spatial_layout=ZERO_PAX_SPATIAL_LAYOUT,
    state_paradigm=ZERO_PAX_STATE_PARADIGM,
    tensor_iso=ZERO_PAX_TENSOR_ISO,
    dtype_codec=ZERO_PAX_DTYPE_CODEC,
    device_codec=ZERO_PAX_DEVICE_CODEC,
    functionalize_module=functionalize_pax_module,
    rng_discipline=ZERO_PAX_RNG_WITNESS,
)


def _linear_pure_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[CompilerTensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine forward pass `x @ w + b` for dialect law verification.

    Args:
        params: Mapping containing `'w'` and `'b'` parameter tensors.
        buffers: Mapping of non-trainable Praxis state buffers.
        inputs: Input tensor tuple `(x, ...)`.

    Returns:
        `Ok((output, buffers))` or `Err(InvariantViolationFault)`.
    """
    if (
        not isinstance(params, Mapping)
        or "w" not in params
        or "b" not in params
        or not isinstance(params["w"], CompilerTensor)
        or not isinstance(params["b"], CompilerTensor)
    ):
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.sample_module.params",
                invariant="expected_w_and_b_tensors",
                context="Expected Mapping with CompilerTensor leaves 'w' and 'b'",
            )
        )
    if not inputs:
        return Err(
            InvariantViolationFault(
                subsystem="zero_pax.sample_module",
                invariant="non_empty_inputs",
                context="Expected at least one input tensor",
            )
        )
    prod = _compiler_matmul(inputs[0], params["w"])
    out = _compiler_add(prod, params["b"])
    return Ok((out, buffers))


def build_default_pax_dialect_samples() -> DialectLawSamples[
    Tensor, str, JaxDevice, PaxModuleLike, JaxArray
]:
    """Construct canonical sample values covering all five `FrontendDialectContract` law axes.

    Includes both a `PurePaxLayerModule` and a composite `BasePraxisLayer` (`MLPBlock`)
    hierarchy to verify recursive nested `TensorTree` functionalization laws.

    Returns:
        Sample suite for `verify_frontend_dialect_laws`.
    """
    t_a = _compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32)
    t_b = _compiler_array([10, 20, 30], dtype=CompilerDType.int32)
    t_w = _compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32)
    t_bias = _compiler_array([0.25, -0.25], dtype=CompilerDType.float32)
    t_step = _compiler_array([1], dtype=CompilerDType.int32)
    pax_a = Tensor.from_compiler_tensor(t_a)
    pax_b = Tensor.from_compiler_tensor(t_b)
    key0 = JaxArray(_compiler_array([0, 0], dtype=CompilerDType.int32))
    key7 = JaxArray(_compiler_array([0, 7], dtype=CompilerDType.int32))
    sample_pure_mod = PurePaxLayerModule(
        params={"w": t_w, "b": t_bias},
        buffers={"step": t_step},
        forward_fn=_linear_pure_forward,
    )
    sample_praxis_mlp = MLPBlock(
        num_layers=2,
        hidden_dims=2,
        params_init=WeightInit(method="xavier", scale=0.5, seed=3),
    )
    _ = sample_praxis_mlp(pax_a)
    return DialectLawSamples(
        frontend_tensors=(pax_a, pax_b),
        compiler_tensors=(t_a, t_b),
        frontend_dtypes=("float32", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(JaxDevice("cpu", 0), JaxDevice("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_pure_mod, sample_praxis_mlp),
        sample_inputs=(t_a,),
        sample_rngs=(key0, key7),
    )


def _index_praxis_layer_slots(
    layer: BasePraxisLayer,
    prefix: str = "",
) -> dict[str, tuple[bool, BasePraxisLayer, str, Tensor]]:
    """Index all leaf trainable parameters and non-trainable buffers across `layer` and its sublayers.

    Args:
        layer: Root or child `BasePraxisLayer` node to inspect.
        prefix: Active slash-delimited scope prefix.

    Returns:
        Dictionary mapping canonical slash-delimited slot paths to `(is_trainable, owner_layer, local_key, current_tensor)`.
    """
    layer._ensure_setup()
    slots: dict[str, tuple[bool, BasePraxisLayer, str, Tensor]] = {}
    child_prefixes: list[str] = []

    for sub_name, sub_layer in sorted(layer.sublayers.items()):
        if isinstance(sub_layer, BasePraxisLayer):
            child_pfx = f"{sub_name}/"
            child_prefixes.append(child_pfx)
            slots.update(_index_praxis_layer_slots(sub_layer, prefix=f"{prefix}{child_pfx}"))

    for p_name, param in sorted(layer.params.items()):
        if any(p_name.startswith(cp) for cp in child_prefixes):
            continue
        slots[f"{prefix}{p_name}"] = (True, layer, p_name, param())

    for b_name, buf in sorted(layer.non_trainable_buffers.items()):
        if any(b_name.startswith(cp) for cp in child_prefixes):
            continue
        slots[f"{prefix}{b_name}"] = (False, layer, b_name, buf())

    return slots


def _sync_hydrated_ancestor_path(
    root: BasePraxisLayer,
    slot_path: str,
    is_trainable: bool,
    hydrated: Tensor,
) -> None:
    """Synchronize `hydrated` across `root` and every intermediate sublayer along `slot_path`.

    Args:
        root: Root `BasePraxisLayer` instance.
        slot_path: Canonical slash-delimited slot path (`'attn/q_norm/scale'`, `'bn/moving_mean'`, etc.).
        is_trainable: `True` for trainable `params`, `False` for `non_trainable_buffers`.
        hydrated: Concrete eager `Tensor` payload.
    """
    target_map = root.params if is_trainable else root.non_trainable_buffers
    target_map[slot_path] = BaseParameter(hydrated)
    if "/" in slot_path:
        parts = slot_path.split("/")
        curr: BasePraxisLayer = root
        for idx, part in enumerate(parts[:-1]):
            sub = curr.sublayers[part]
            assert isinstance(sub, BasePraxisLayer)
            rem_key = "/".join(parts[idx + 1 :])
            sub_map = sub.params if is_trainable else sub.non_trainable_buffers
            sub_map[rem_key] = BaseParameter(hydrated)
            curr = sub


def hydrate_pax_layer_from_archive(
    layer: BasePraxisLayer,
    archive: FrozenTensorArchive,
    mapping: Mapping[str, str],
) -> None:
    """Populate nested `params` and `non_trainable_buffers` on `layer` from a `FrozenTensorArchive`.

    Accepts both slash-delimited (`'attn/q_norm/scale'`) and dot-delimited (`'attn.q_norm.scale'`)
    slot paths in `mapping`, reshapes flat archive entries to each allocated slot's concrete shape
    and dtype, and updates `layer` atomically after validating all entries.

    Args:
        layer: Target `BasePraxisLayer` hierarchy to hydrate.
        archive: Canonical immutable `FrozenTensorArchive` holding flat `float` payloads.
        mapping: Mapping from layer parameter/buffer slot path to archive entry key
            (also accepts `{archive_key: slot_path}` when unambiguous).
    """
    with eager_execution_scope():
        slot_index = _index_praxis_layer_slots(layer)
        archive_dict = archive.to_dict()
        layer_label = layer.name or "BasePraxisLayer"
        staged: list[tuple[str, bool, BasePraxisLayer, str, Tensor]] = []

        for raw_k, raw_v in mapping.items():
            norm_k = raw_k.strip().replace(".", "/").strip("/")
            norm_v = raw_v.strip().replace(".", "/").strip("/")
            if norm_k in slot_index:
                slot_path = norm_k
                archive_key = raw_v
            elif norm_v in slot_index and raw_k in archive_dict:
                slot_path = norm_v
                archive_key = raw_k
            else:
                raise_pax_domain_error(
                    LayerParameterDomainFault(
                        layer_name=layer_label,
                        param_name=raw_k,
                        constraint=f"Unknown parameter or buffer slot {raw_k!r} on {layer_label!r}.",
                        is_key_error=True,
                    )
                )

            if archive_key not in archive_dict:
                raise_pax_domain_error(
                    LayerParameterDomainFault(
                        layer_name=layer_label,
                        param_name=archive_key,
                        constraint=(
                            f"Archive entry {archive_key!r} mapped to {slot_path!r} "
                            "is missing from FrozenTensorArchive."
                        ),
                        is_key_error=True,
                    )
                )

            is_trainable, owner_layer, local_key, cur_tensor = slot_index[slot_path]
            flat_vals = archive_dict[archive_key]
            if len(flat_vals) != cur_tensor.size:
                raise_pax_domain_error(
                    ShapeBroadcastDomainFault(
                        lhs_shape=(len(flat_vals),),
                        rhs_shape=cur_tensor.shape,
                        operation="hydrate_pax_layer_from_archive",
                        detail=(
                            f"Archive entry {archive_key!r} has {len(flat_vals)} elements, "
                            f"expected {cur_tensor.size} for slot {slot_path!r} of shape {cur_tensor.shape}."
                        ),
                    )
                )
            hydrated_t = Tensor(flat_vals, cur_tensor.shape, dtype=cur_tensor.dtype)
            staged.append((slot_path, is_trainable, owner_layer, local_key, hydrated_t))

        for slot_path, is_trainable, owner_layer, local_key, hydrated_t in staged:
            if is_trainable:
                owner_layer.register_parameter(local_key, hydrated_t)
            else:
                owner_layer.register_buffer(local_key, hydrated_t)
            _sync_hydrated_ancestor_path(layer, slot_path, is_trainable, hydrated_t)


def verify_zero_pax_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that `ZERO_PAX_DIALECT_CONTRACT` satisfies all `FrontendDialectContract` laws.

    Returns:
        `Valid(None)` when all isomorphism, codec, module, and RNG laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_PAX_DIALECT_CONTRACT,
        ZERO_PAX_EQUALITY_WITNESSES,
        build_default_pax_dialect_samples(),
    )


__all__ = [
    "COMPILER_TENSOR_VALUE_EQ",
    "ConvKernelLayout",
    "DType",
    "Device",
    "DeviceType",
    "OpSchema",
    "PaxModuleLike",
    "PurePaxLayerModule",
    "PyTreeNodeTypeclass",
    "SpatialLayout",
    "StateParadigm",
    "TreeDef",
    "ZERO_PAX_CONV_KERNEL_LAYOUT",
    "ZERO_PAX_DEVICE_CODEC",
    "ZERO_PAX_DEVICE_EQ",
    "ZERO_PAX_DIALECT_CONTRACT",
    "ZERO_PAX_DTYPE_CODEC",
    "ZERO_PAX_DTYPE_STR_EQ",
    "ZERO_PAX_EQUALITY_WITNESSES",
    "ZERO_PAX_JAX_ARRAY_EQ",
    "ZERO_PAX_JAX_ARRAY_ISO",
    "ZERO_PAX_RNG_WITNESS",
    "ZERO_PAX_SPATIAL_LAYOUT",
    "ZERO_PAX_STATE_PARADIGM",
    "ZERO_PAX_TENSOR_EQ",
    "ZERO_PAX_TENSOR_ISO",
    "build_default_pax_dialect_samples",
    "functionalize_pax_module",
    "hydrate_pax_layer_from_archive",
    "jax_array_to_compiler_tensor",
    "verify_zero_pax_dialect_contract",
]
