"""SPMD mesh, PartitionSpec, NamedSharding, and autodiff checkpointing bridges for zero_pax.praxis."""

from __future__ import annotations

from collections.abc import Callable

from ml_switcheroo_types import (
    SHARDING_LATTICE,
    LogicalAxis,
    LogicalMesh,
    ShardingLatticeElem,
)
from ml_switcheroo_types import PartitionSpec as IRPartitionSpec
from zero_jax import NamedSharding, ad_checkpoint, checkpoint
from zero_jax._types import ConfigValue as JaxConfigValue
from zero_jax._types import PyTree as JaxPyTree
from zero_jax._types import VariadicCallable
from zero_jax.numpy import ndarray as JaxArray
from zero_jax.sharding import Mesh, PartitionSpec

from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers.enums import AutodiffCheckpointType
from zero_pax.types import SplitDimsMapping, Tensor


def _compute_mesh_shape(layer: BasePraxisLayer) -> tuple[int, ...]:
    """Compute the combined logical device mesh shape from `ici_mesh_shape` and `dcn_mesh_shape`.

    Args:
        layer: Praxis layer carrying optional `ici_mesh_shape` and `dcn_mesh_shape` sequences.

    Returns:
        Combined positive integer mesh shape tuple (defaults to `(1,)` when unset).
    """
    ici = tuple(max(1, int(d)) for d in layer.ici_mesh_shape) if layer.ici_mesh_shape else ()
    dcn = tuple(max(1, int(d)) for d in layer.dcn_mesh_shape) if layer.dcn_mesh_shape else ()
    if ici and dcn and len(ici) == len(dcn):
        return tuple(a * b for a, b in zip(ici, dcn, strict=True))
    if ici:
        return ici + dcn
    if dcn:
        return dcn
    if layer.mesh_axis_names:
        return (1,) * len(layer.mesh_axis_names)
    return (1,)


def _resolve_axis_names(layer: BasePraxisLayer, rank: int) -> tuple[str, ...]:
    """Resolve `rank` logical mesh axis names from `layer.mesh_axis_names` or canonical defaults.

    Args:
        layer: Praxis layer carrying optional `mesh_axis_names`.
        rank: Target number of mesh dimensions.

    Returns:
        Tuple of `rank` axis name strings.
    """
    if layer.mesh_axis_names and len(layer.mesh_axis_names) == rank:
        return tuple(str(ax) for ax in layer.mesh_axis_names)
    if layer.mesh_axis_names:
        provided = [str(ax) for ax in layer.mesh_axis_names[:rank]]
        while len(provided) < rank:
            provided.append(f"axis_{len(provided)}")
        return tuple(provided)
    return tuple(f"axis_{idx}" for idx in range(rank))


def build_logical_mesh(layer: BasePraxisLayer) -> LogicalMesh:
    """Construct an `ml_switcheroo_ir.LogicalMesh` from `layer`'s SPMD mesh annotations.

    Args:
        layer: Praxis layer holding `ici_mesh_shape`, `dcn_mesh_shape`, and `mesh_axis_names`.

    Returns:
        `LogicalMesh` mapping each resolved mesh axis name to its logical device count.
    """
    shape = _compute_mesh_shape(layer)
    names = _resolve_axis_names(layer, len(shape))
    axes_dict: dict[str, int] = dict(zip(names, shape, strict=True))
    return LogicalMesh(shape=axes_dict)


def build_jax_mesh(layer: BasePraxisLayer) -> Mesh:
    """Construct a `zero_jax.sharding.Mesh` from `layer`'s SPMD mesh annotations.

    Args:
        layer: Praxis layer holding `ici_mesh_shape`, `dcn_mesh_shape`, and `mesh_axis_names`.

    Returns:
        Configured `zero_jax.sharding.Mesh` over synthetic CPU device handles matching mesh volume.
    """
    shape = _compute_mesh_shape(layer)
    names = _resolve_axis_names(layer, len(shape))
    total_devices = 1
    for dim in shape:
        total_devices *= dim
    devices: tuple[JaxConfigValue, ...] = tuple(f"cpu:{idx}" for idx in range(total_devices))
    return Mesh(devices=devices, axis_names=names, size=total_devices)


def split_dims_to_ir_partition_spec(mapping: SplitDimsMapping) -> IRPartitionSpec:
    """Lower a Praxis `SplitDimsMapping` into an `ml_switcheroo_ir.PartitionSpec`.

    Args:
        mapping: Optional sequence of axis names (`str`, `Sequence[str]`, or `None`) per tensor axis.

    Returns:
        `ml_switcheroo_ir.PartitionSpec` instance.
    """
    if mapping is None:
        return IRPartitionSpec(axes=())
    normalized: list[str | tuple[str, ...] | None] = []
    for entry in mapping:
        if entry is None or isinstance(entry, str):
            normalized.append(entry)
        else:
            seq_strs = tuple(str(item) for item in entry)
            normalized.append(seq_strs if seq_strs else None)
    return IRPartitionSpec(axes=tuple(normalized))


def split_dims_to_partition_spec(mapping: SplitDimsMapping) -> PartitionSpec:
    """Lower a Praxis `SplitDimsMapping` into a `zero_jax.sharding.PartitionSpec`.

    Args:
        mapping: Optional sequence of axis names (`str`, `Sequence[str]`, or `None`) per tensor axis.

    Returns:
        `zero_jax.sharding.PartitionSpec` instance.
    """
    if mapping is None:
        return PartitionSpec()
    spec_args: list[str | tuple[str, ...] | None] = []
    for entry in mapping:
        if entry is None or isinstance(entry, str):
            spec_args.append(entry)
        else:
            seq_strs = tuple(str(item) for item in entry)
            spec_args.append(seq_strs if seq_strs else None)
    return PartitionSpec(*spec_args)


def build_named_sharding(layer: BasePraxisLayer, mapping: SplitDimsMapping) -> NamedSharding:
    """Build a `zero_jax.NamedSharding` pairing `build_jax_mesh(layer)` with `mapping`.

    Args:
        layer: Praxis layer supplying mesh topology annotations.
        mapping: Tensor axis sharding specification (`WeightSharding.wt` or `ActivationSharding.out`).

    Returns:
        `zero_jax.NamedSharding` ready for SPMD placement or validation.
    """
    mesh = build_jax_mesh(layer)
    spec = split_dims_to_partition_spec(mapping)
    return NamedSharding(mesh=mesh, spec=spec)


def resolve_checkpoint_policy(
    policy: AutodiffCheckpointType | str,
) -> VariadicCallable[bool]:
    """Map a Praxis `AutodiffCheckpointType` (or policy string) to a `zero_jax.ad_checkpoint` policy.

    Args:
        policy: `AutodiffCheckpointType` enum member or policy value string.

    Returns:
        `zero_jax.ad_checkpoint` residual-saving policy predicate.
    """
    raw = policy.value if isinstance(policy, AutodiffCheckpointType) else policy.strip().lower()
    if raw == AutodiffCheckpointType.SAVE_EVERYTHING.value:
        return ad_checkpoint.everything_saveable
    if raw == AutodiffCheckpointType.SAVE_NOTHING.value:
        return ad_checkpoint.nothing_saveable
    if raw in (
        AutodiffCheckpointType.SAVE_DOT_ONLY.value,
        AutodiffCheckpointType.SAVE_DOT_FOR_MLPERF_200B.value,
        AutodiffCheckpointType.SAVE_DOT_EXCEPT_LOGITS.value,
        AutodiffCheckpointType.SAVE_DOT_EXCEPT_LOGITS_FFN1.value,
    ):
        return ad_checkpoint.checkpoint_dots
    if raw == AutodiffCheckpointType.SAVE_DOT_WITH_NO_BATCH_DIM.value:
        return ad_checkpoint.checkpoint_dots_with_no_batch_dims
    return ad_checkpoint.save_only_these_names(raw)


def apply_autodiff_checkpoint(
    fn: Callable[[JaxArray], JaxArray],
    policy: AutodiffCheckpointType | str = AutodiffCheckpointType.SAVE_NOTHING,
) -> Callable[[JaxArray], JaxArray]:
    """Wrap a `JaxArray -> JaxArray` stage function with `zero_jax.checkpoint` rematerialization.

    Args:
        fn: Pure single-input `JaxArray` stage function.
        policy: Praxis `AutodiffCheckpointType` enum or policy string.

    Returns:
        Rematerialized `JaxArray -> JaxArray` callable governed by `policy`.
    """
    jax_policy = resolve_checkpoint_policy(policy)

    def _variadic_stage(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Variadic PyTree adapter invoking `fn` on the leading `JaxArray` argument.

        Args:
            *args: Positional PyTree arguments (`args[0]` is the stage input `JaxArray`).
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Stage output `JaxArray` as a `JaxPyTree`.
        """
        _ = kwargs
        first = args[0]
        arr_in = first if isinstance(first, JaxArray) else Tensor((0.0,), ()).to_jax()
        return fn(arr_in)

    remat_fn: VariadicCallable[JaxPyTree] = checkpoint(_variadic_stage, policy=jax_policy)

    def _wrapped(x: JaxArray) -> JaxArray:
        """Invoke the rematerialized stage function on `x`.

        Args:
            x: Input `JaxArray`.

        Returns:
            Stage output `JaxArray`.
        """
        out = remat_fn(x)
        return out if isinstance(out, JaxArray) else x

    return _wrapped


__all__ = [
    "IRPartitionSpec",
    "LogicalAxis",
    "LogicalMesh",
    "SHARDING_LATTICE",
    "ShardingLatticeElem",
    "apply_autodiff_checkpoint",
    "build_jax_mesh",
    "build_logical_mesh",
    "build_named_sharding",
    "resolve_checkpoint_policy",
    "split_dims_to_ir_partition_spec",
    "split_dims_to_partition_spec",
]
