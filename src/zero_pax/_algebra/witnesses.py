"""Explicit typeclass witnesses, PyTree registrations, Monoid folds, codecs, and ProvenGraph IR verification."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias, TypeVar

from ml_switcheroo_compiler import (
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    UTF8_BYTES_STR_CODEC,
    FrozenTensorArchive,
)
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.tree_util import (
    AuxData,
    PyTreeNodeTypeclass,
    is_registered_pytree_node,
)
from ml_switcheroo_compiler.tree_util import (
    register_pytree_node as _register_compiler_pytree_node,
)
from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Codec,
    CodecError,
    Eq,
    Err,
    FrozenLogicalGraph,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalGraph,
    Monoid,
    NodeId,
    Ok,
    Pretty,
    ProvenGraph,
    Result,
    SchemaValidationBatchError,
    Semigroup,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_ir.typeclasses import compose_codec
from ml_switcheroo_ir.typeclasses.algebra import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    tuple_monoid,
)

from zero_pax._algebra.dialect import ZERO_PAX_TENSOR_EQ
from zero_pax._algebra.errors import (
    IrUpstreamDomainFault,
    LayerParameterDomainFault,
    ZeroPaxDomainError,
)
from zero_pax._tensor_core import Tensor, resolve_dtype_result
from zero_pax.types import BaseParameter

_T = TypeVar("_T")
_M = TypeVar("_M")

TensorEndoFn: TypeAlias = Callable[[Tensor], Tensor]

FLOAT_SUM_MONOID: Monoid[float] = Monoid(
    empty=lambda: 0.0,
    semigroup=Semigroup(combine=lambda lhs, rhs: lhs + rhs),
)

DIAGNOSTIC_TUPLE_MONOID: Monoid[tuple[str, ...]] = tuple_monoid()

PAX_TENSOR_PRETTY: Pretty[Tensor] = Pretty(render=repr)

BASE_PARAMETER_EQ: Eq[BaseParameter] = Eq(eq=lambda lhs, rhs: ZERO_PAX_TENSOR_EQ.eq(lhs(), rhs()))
BASE_PARAMETER_PRETTY: Pretty[BaseParameter] = Pretty(
    render=lambda param: f"BaseParameter({param()!r})"
)


def _identity_tensor_fn(x: Tensor) -> Tensor:
    """Return `x` unchanged as the unit element of `LAYER_ENDOMORPHISM_MONOID`.

    Args:
        x: Input `Tensor`.

    Returns:
        Unchanged `Tensor`.
    """
    return x


def _compose_tensor_fns(first: TensorEndoFn, second: TensorEndoFn) -> TensorEndoFn:
    """Compose two `Tensor -> Tensor` layer transformations sequentially (`x -> second(first(x))`).

    Args:
        first: First layer transformation applied to the input tensor.
        second: Second layer transformation applied to `first(x)`.

    Returns:
        Sequentially composed `TensorEndoFn`.
    """

    def _chained(x: Tensor) -> Tensor:
        """Apply `first` followed by `second` to `x`.

        Args:
            x: Input `Tensor`.

        Returns:
            Transformed `Tensor`.
        """
        return second(first(x))

    return _chained


LAYER_ENDOMORPHISM_MONOID: Monoid[TensorEndoFn] = Monoid(
    empty=lambda: _identity_tensor_fn,
    semigroup=Semigroup(combine=_compose_tensor_fns),
)


def _flatten_base_parameter_compiler(
    param: BaseParameter,
) -> tuple[Sequence[OpValue], AuxData]:
    """Flatten `BaseParameter` for `ml_switcheroo_compiler.tree_util` into a compiler `Tensor` leaf.

    Args:
        param: `BaseParameter` container to flatten.

    Returns:
        Tuple `((compiler_tensor,), dtype_name)`.
    """
    t = param()
    return ((t.to_compiler_tensor(),), t.dtype.value)


def _unflatten_base_parameter_compiler(
    aux_data: AuxData,
    children: Sequence[OpValue],
) -> BaseParameter:
    """Reconstruct a `BaseParameter` from flattened compiler `Tensor` children and `aux_data`.

    Args:
        aux_data: Original `DType` value string recorded during flattening.
        children: Sequence containing the single parameter `OpValue` leaf.

    Returns:
        Reconstructed `BaseParameter`.
    """
    dtype_name = aux_data if isinstance(aux_data, str) else "float32"
    comp_leaf = ensure_tensor(children[0])
    restored = Tensor.from_compiler_tensor(comp_leaf).astype(dtype_name)
    return BaseParameter(restored)


def ensure_pax_pytree_registrations() -> PyTreeNodeTypeclass[BaseParameter]:
    """Idempotently register `BaseParameter` with `ml_switcheroo_compiler.tree_util`.

    `zero_jax.tree_util` traverses `BaseParameter` natively via its structural
    `TupleMappableDataclassProtocol` (`to_tuple` / `from_tuple`) witness.

    Returns:
        Registered `PyTreeNodeTypeclass[BaseParameter]` dictionary.
    """
    if not is_registered_pytree_node(BaseParameter):
        return _register_compiler_pytree_node(
            BaseParameter,
            _flatten_base_parameter_compiler,
            _unflatten_base_parameter_compiler,
        )
    return PyTreeNodeTypeclass(
        node_type=BaseParameter,
        flatten_fn=_flatten_base_parameter_compiler,
        unflatten_fn=_unflatten_base_parameter_compiler,
    )


BASE_PARAMETER_PYTREE_TYPECLASS: PyTreeNodeTypeclass[BaseParameter] = (
    ensure_pax_pytree_registrations()
)


def _encode_pax_param_map_json(params: Mapping[str, Tensor]) -> str:
    """Encode a `Mapping[str, Tensor]` parameter dictionary into canonical sorted-key JSON text.

    Args:
        params: Mapping of parameter names to `zero_pax.Tensor` values.

    Returns:
        Deterministic JSON string preserving each tensor's `shape`, `dtype`, and `flat_data`.
    """
    payload: dict[str, dict[str, list[int] | list[float] | str]] = {
        str(k): {
            "dtype": v.dtype.value,
            "flat": list(v.flat_data),
            "shape": list(v.shape),
        }
        for k, v in sorted(params.items())
    }
    return json.dumps(payload, sort_keys=True)


def _decode_pax_param_map_json(wire: str) -> Result[CodecError, Mapping[str, Tensor]]:
    """Decode canonical JSON text produced by `PARAMETER_ARCHIVE_JSON_CODEC` into `dict[str, Tensor]`.

    Args:
        wire: Encoded JSON parameter archive string.

    Returns:
        `Ok(dict[str, Tensor])` or `Err(CodecError)`.
    """
    try:
        parsed = json.loads(wire)
    except ValueError as exc:
        return Err(
            CodecError(
                path=("params",),
                expected="valid JSON object",
                actual_description="malformed JSON",
                message=str(exc),
            )
        )
    if not isinstance(parsed, dict):
        return Err(
            CodecError(
                path=("params",),
                expected="JSON object mapping parameter names to tensor descriptors",
                actual_description=repr(type(parsed)),
                message="Parameter archive root must be a JSON object.",
            )
        )
    restored: dict[str, Tensor] = {}
    for key, entry in parsed.items():
        if not isinstance(entry, dict):
            return Err(
                CodecError(
                    path=("params", str(key)),
                    expected="tensor descriptor object",
                    actual_description=repr(type(entry)),
                    message=f"Entry {key!r} must be a JSON object.",
                )
            )
        raw_dtype = entry.get("dtype")
        raw_shape = entry.get("shape")
        raw_flat = entry.get("flat")
        if (
            not isinstance(raw_dtype, str)
            or not isinstance(raw_shape, list)
            or not isinstance(raw_flat, list)
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in raw_shape)
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_flat)
        ):
            return Err(
                CodecError(
                    path=("params", str(key)),
                    expected="{dtype: str, shape: list[int], flat: list[float]}",
                    actual_description=repr(entry),
                    message=f"Malformed tensor descriptor for key {key!r}.",
                )
            )
        dt_res = resolve_dtype_result(raw_dtype)
        if isinstance(dt_res, Err) or dt_res.value is None:
            return Err(
                CodecError(
                    path=("params", str(key), "dtype"),
                    expected="supported Pax DType string",
                    actual_description=raw_dtype,
                    message=f"Unsupported tensor dtype for key {key!r}: {raw_dtype!r}",
                )
            )
        shape_tuple = tuple(int(d) for d in raw_shape)
        flat_vals = [float(v) for v in raw_flat]
        restored[str(key)] = Tensor(flat_vals, shape_tuple, dtype=dt_res.value)
    return Ok(restored)


PARAMETER_ARCHIVE_JSON_CODEC: Codec[str, Mapping[str, Tensor]] = Codec(
    encode=_encode_pax_param_map_json,
    decode=_decode_pax_param_map_json,
)

PARAMETER_ARCHIVE_CODEC: Codec[bytes, Mapping[str, Tensor]] = compose_codec(
    UTF8_BYTES_STR_CODEC,
    PARAMETER_ARCHIVE_JSON_CODEC,
)


def params_to_frozen_archive(
    params: Mapping[str, Tensor],
) -> Result[ZeroPaxDomainError, FrozenTensorArchive]:
    """Convert a `Mapping[str, Tensor]` into an immutable `FrozenTensorArchive`.

    Args:
        params: Mapping of scoped parameter names to `Tensor` values.

    Returns:
        `Ok(FrozenTensorArchive)` when all tensor elements are finite, else `Err(LayerParameterDomainFault)`.
    """
    entries: list[tuple[str, tuple[float, ...]]] = []
    for name, tensor in sorted(params.items()):
        if not all(v == v and abs(v) != float("inf") for v in tensor.flat_data):
            return Err(
                LayerParameterDomainFault(
                    layer_name="FrozenTensorArchive",
                    param_name=name,
                    constraint=f"Parameter {name!r} contains non-finite values and cannot be archived.",
                )
            )
        entries.append((name, tensor.flat_data))
    return Ok(FrozenTensorArchive(entries=tuple(entries)))


def pytree_fold_map(
    leaves: Sequence[_T],
    monoid: Monoid[_M],
    project: Callable[[_T], _M],
) -> _M:
    """Fold a sequence of flattened PyTree leaves through a `Monoid[_M]` witness.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        monoid: Target `Monoid[_M]` algebraic dictionary.
        project: Projection mapping each leaf `_T` into `_M`.

    Returns:
        Accumulated monoidal value across all leaves (`monoid.empty()` when `leaves` is empty).
    """
    return monoid.mconcat(project(leaf) for leaf in leaves)


def pytree_leaves_all(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate universal quantification across `leaves` via `BOOL_ALL_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        True if `predicate(leaf)` holds for every leaf, False otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ALL_MONOID, predicate)


def pytree_leaves_any(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate existential quantification across `leaves` via `BOOL_ANY_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        True if `predicate(leaf)` holds for at least one leaf, False otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ANY_MONOID, predicate)


def pytree_leaves_sum(
    leaves: Sequence[_T],
    project: Callable[[_T], float],
) -> float:
    """Accumulate scalar projections across `leaves` via `FLOAT_SUM_MONOID`.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        project: Scalar projection mapping each leaf to a `float`.

    Returns:
        Monoidal sum across all projected leaves (`0.0` when `leaves` is empty).
    """
    return pytree_fold_map(leaves, FLOAT_SUM_MONOID, project)


def prove_pax_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroPaxDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that `graph` is a topologically sorted DAG, returning `ProvenGraph[AcyclicSortedPhase]`.

    Args:
        graph: Candidate `LogicalGraph` to prove acyclic.

    Returns:
        `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_pax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` (shape/const prop + CSE + DCE) to `proven`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Optimized `ProvenGraph[AcyclicSortedPhase]` witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_pax_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroPaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade `ProvenGraph[AcyclicSortedPhase]` to cumulative `ProvenGraph[AcyclicAndSchemaPhase]`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicAndSchemaPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamDomainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def upgrade_pax_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroPaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade `ProvenGraph[AcyclicAndSchemaPhase]` to cumulative `ProvenGraph[AcyclicSchemaShardingPhase]`.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(
            IrUpstreamDomainFault(ShardingValidationBatchError(diagnostics=sharding_val.errors))
        )
    return Ok(sharding_val.value)


def compile_verified_pax_graph(
    graph: LogicalGraph,
) -> Result[ZeroPaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema validation, and sharding validation.

    Args:
        graph: Candidate `LogicalGraph` to verify and optimize.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or `Err(ZeroPaxDomainError)`.
    """
    acyclic_res = prove_pax_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_pax_graph(acyclic_res.value)
    schema_res = upgrade_pax_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_pax_graph_sharding(schema_res.value)


def freeze_pax_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable `LogicalGraph` into an immutable, hashable `FrozenLogicalGraph`.

    Args:
        graph: Mutable `LogicalGraph` instance.

    Returns:
        Immutable `FrozenLogicalGraph` supporting `FROZEN_LOGICAL_GRAPH_EQ` and `FROZEN_LOGICAL_GRAPH_HASH`.
    """
    return freeze_graph(graph)


__all__ = [
    "BASE_PARAMETER_EQ",
    "BASE_PARAMETER_PRETTY",
    "BASE_PARAMETER_PYTREE_TYPECLASS",
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "DIAGNOSTIC_TUPLE_MONOID",
    "FLOAT_SUM_MONOID",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FROZEN_TENSOR_ARCHIVE_CODEC",
    "FROZEN_TENSOR_ARCHIVE_EQ",
    "LAYER_ENDOMORPHISM_MONOID",
    "PARAMETER_ARCHIVE_CODEC",
    "PARAMETER_ARCHIVE_JSON_CODEC",
    "PAX_TENSOR_PRETTY",
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "FrozenLogicalGraph",
    "FrozenTensorArchive",
    "ProvenGraph",
    "TensorEndoFn",
    "compile_verified_pax_graph",
    "ensure_pax_pytree_registrations",
    "freeze_pax_graph",
    "optimize_proven_pax_graph",
    "params_to_frozen_archive",
    "prove_pax_graph_acyclic",
    "pytree_fold_map",
    "pytree_leaves_all",
    "pytree_leaves_any",
    "pytree_leaves_sum",
    "upgrade_pax_graph_schema",
    "upgrade_pax_graph_sharding",
]
