"""Explicit typeclass witnesses, PyTree registrations, Monoid folds, codecs, and ProvenGraph IR verification."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias, TypeVar

import ml_switcheroo_compiler.transforms.autodiff as _compiler_ad_bootstrap
import zero_optax as _optax_ad_bootstrap
from ml_switcheroo_compiler import (
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    UTF8_BYTES_STR_CODEC,
    FrozenTensorArchive,
)
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.transforms.autodiff_rules.common import (
    UnconnectedGradients,
    register_differentiable_op_witness,
)
from ml_switcheroo_compiler.transforms.autodiff_rules.vjp_registry import (
    _VJP_REGISTRY,
    VJPRuleCallable,
)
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
    AttributeValue,
    FrozenLogicalGraph,
    GraphCycleDiagnosticError,
    LogicalGraph,
    LogicalNode,
    ProvenGraph,
    SchemaValidationBatchError,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    resolve_canonical_op_domain,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    SHARDING_EQ,
    SHARDING_HASH,
    SHARDING_LATTICE,
    SHARDING_MONOID,
    SHARDING_PRETTY,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    Codec,
    CodecError,
    Eq,
    Err,
    Invalid,
    LogicalAxis,
    LogicalMesh,
    Monoid,
    NodeId,
    Ok,
    PartitionSpec,
    Pretty,
    Result,
    Semigroup,
    ShardingLatticeElem,
    TreeDef,
    compose_codec,
    tuple_eq,
    tuple_hash_witness,
    tuple_monoid,
    tuple_ord,
)
from ml_switcheroo_types import PyTreeNodeTypeclass as Tier0PyTreeNodeTypeclass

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


def _as_concrete_int_shape(
    raw_dims: Sequence[OpValue],
) -> tuple[int, ...] | None:
    """Extract a concrete integer shape tuple if every element of `raw_dims` is a plain `int`.

    Args:
        raw_dims: Candidate shape dimension sequence from `LogicalNode.shape_metadata` or `TensorSpec.shape`.

    Returns:
        Tuple of integers when all dimensions are concrete non-boolean ints, else `None`.
    """
    out: list[int] = []
    for d in raw_dims:
        if isinstance(d, int) and not isinstance(d, bool):
            out.append(d)
        else:
            return None
    return tuple(out)


def _lookup_graph_node_shape(graph: LogicalGraph, node_id: str) -> tuple[int, ...] | None:
    """Resolve concrete integer shape metadata for `node_id` from `graph.nodes` or `graph.input_specs`.

    Args:
        graph: Active `LogicalGraph` undergoing reverse-mode VJP construction.
        node_id: Target primal or adjoint node identifier.

    Returns:
        Concrete integer shape tuple if available, else `None`.
    """
    node = graph.nodes.get(node_id)
    if node is not None and isinstance(node.shape_metadata, tuple):
        parsed = _as_concrete_int_shape(node.shape_metadata)
        if parsed is not None:
            return parsed
    spec = graph.input_specs.get(node_id)
    if spec is not None:
        return _as_concrete_int_shape(spec.shape)
    return None


def _emit_pax_vjp_node(
    graph: LogicalGraph,
    op_type: str,
    inputs: Sequence[str],
    *,
    attrs: Mapping[str, AttributeValue] | None = None,
    shape_meta: tuple[int, ...] | None = None,
    prefix: str = "pax_vjp",
) -> str:
    """Create and attach a canonically domained `LogicalNode` inside `graph` for reverse-mode autodiff.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        op_type: Canonical IR/ONNX operator mnemonic.
        inputs: Ordered input node IDs.
        attrs: Optional operator attributes.
        shape_meta: Optional output integer shape metadata.
        prefix: Node identifier prefix.

    Returns:
        Newly minted node ID registered on `graph.nodes`.
    """
    resolved = resolve_canonical_op_domain(op_type)
    domain = str(resolved.value[0]) if isinstance(resolved, Ok) else "ai.custom"
    nid = f"{prefix}_{op_type.lower()}_{uuid.uuid4().hex[:6]}"
    graph.nodes[nid] = LogicalNode(
        id=nid,
        op_type=op_type,
        domain=domain,
        inputs=list(inputs),
        outputs=[nid],
        attributes=dict(attrs) if attrs else {},
        shape_metadata=shape_meta,
    )
    return nid


def _unbroadcast_vjp_adjoint(
    graph: LogicalGraph,
    adj_id: str,
    out_shape: tuple[int, ...] | None,
    target_shape: tuple[int, ...] | None,
) -> str:
    """Reduce and reshape a broadcast adjoint `adj_id` from `out_shape` back to `target_shape`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        adj_id: Unreduced adjoint node identifier.
        out_shape: Broadcast output shape tuple.
        target_shape: Primal operand shape tuple.

    Returns:
        Reduced and reshaped adjoint node identifier.
    """
    if out_shape is None or target_shape is None or out_shape == target_shape:
        return adj_id
    lead = len(out_shape) - len(target_shape)
    reduce_axes: list[int] = list(range(max(0, lead)))
    for idx, t_dim in enumerate(target_shape):
        out_ax = lead + idx
        if out_ax >= 0 and t_dim == 1 and out_shape[out_ax] != 1:
            reduce_axes.append(out_ax)
    cur_id = adj_id
    if reduce_axes:
        reduced_dims: list[int] = []
        red_set = set(reduce_axes)
        for ax, dim in enumerate(out_shape):
            if ax not in red_set:
                reduced_dims.append(dim)
        cur_id = _emit_pax_vjp_node(
            graph,
            "ReduceSum",
            [cur_id],
            attrs={"axes": reduce_axes, "keepdims": 0},
            shape_meta=tuple(reduced_dims),
        )
    return _emit_pax_vjp_node(
        graph,
        "Reshape",
        [cur_id],
        attrs={"shape": list(target_shape)},
        shape_meta=target_shape,
    )


def _pax_where_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Analytical reverse-mode VJP for 3-input `Where(condition, x, y)`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Where` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        3-tuple `(UnconnectedGradients.ZERO, grad_x, grad_y)`.
    """
    cond_id, x_id, y_id = node.inputs[0], node.inputs[1], node.inputs[2]
    parsed_node_shape = (
        _as_concrete_int_shape(node.shape_metadata)
        if isinstance(node.shape_metadata, tuple)
        else None
    )
    out_shape = (
        parsed_node_shape
        if parsed_node_shape is not None
        else _lookup_graph_node_shape(graph, cotangent)
    )
    zero_id = _emit_pax_vjp_node(graph, "ZerosLike", [cotangent], shape_meta=out_shape)
    raw_dx = _emit_pax_vjp_node(
        graph,
        "Where",
        [cond_id, cotangent, zero_id],
        shape_meta=out_shape,
    )
    raw_dy = _emit_pax_vjp_node(
        graph,
        "Where",
        [cond_id, zero_id, cotangent],
        shape_meta=out_shape,
    )
    dx = _unbroadcast_vjp_adjoint(graph, raw_dx, out_shape, _lookup_graph_node_shape(graph, x_id))
    dy = _unbroadcast_vjp_adjoint(graph, raw_dy, out_shape, _lookup_graph_node_shape(graph, y_id))
    return (UnconnectedGradients.ZERO, dx, dy)


def _pax_concat_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Analytical reverse-mode VJP for N-ary `Concat` / `Concatenate` via per-operand `Slice`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Concat` or `Concatenate` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        Tuple of sliced cotangent node IDs matching `len(node.inputs)`.
    """
    attrs = node.attributes or {}
    raw_ax = attrs.get("axis", 0)
    ax_int = int(raw_ax) if isinstance(raw_ax, int) and not isinstance(raw_ax, bool) else 0
    first_shape = _lookup_graph_node_shape(graph, node.inputs[0]) if node.inputs else None
    rank = len(first_shape) if first_shape is not None else 1
    norm_ax = ax_int + rank if ax_int < 0 else ax_int

    offset = 0
    adjoints: list[str | UnconnectedGradients] = []
    for inp_id in node.inputs:
        inp_shape = _lookup_graph_node_shape(graph, inp_id)
        dim_len = inp_shape[norm_ax] if (inp_shape is not None and norm_ax < len(inp_shape)) else 1
        sliced_id = _emit_pax_vjp_node(
            graph,
            "Slice",
            [cotangent],
            attrs={"starts": [offset], "ends": [offset + dim_len], "axes": [norm_ax]},
            shape_meta=inp_shape,
        )
        adjoints.append(sliced_id)
        offset += dim_len
    return tuple(adjoints)


def _pax_pad_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Analytical reverse-mode VJP for `Pad` by slicing away padded border regions.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `Pad` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        Tuple `(grad_input, ZERO, ...)` matching `len(node.inputs)`.
    """
    inp_id = node.inputs[0]
    inp_shape = _lookup_graph_node_shape(graph, inp_id)
    attrs = node.attributes or {}
    raw_pw = attrs.get("pad_width")
    starts: list[int] = []
    ends: list[int] = []
    axes: list[int] = []
    if inp_shape is not None and isinstance(raw_pw, (list, tuple)):
        for ax, dim_len in enumerate(inp_shape):
            if ax < len(raw_pw):
                pair = raw_pw[ax]
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    b_pad = int(pair[0]) if isinstance(pair[0], int) else 0
                    a_pad = int(pair[1]) if isinstance(pair[1], int) else 0
                    if b_pad > 0 or a_pad > 0:
                        starts.append(b_pad)
                        ends.append(b_pad + dim_len)
                        axes.append(ax)
    grad_x = (
        _emit_pax_vjp_node(
            graph,
            "Slice",
            [cotangent],
            attrs={"starts": starts, "ends": ends, "axes": axes},
            shape_meta=inp_shape,
        )
        if axes
        else cotangent
    )
    trailing = tuple(UnconnectedGradients.ZERO for _ in range(max(0, len(node.inputs) - 1)))
    return (grad_x, *trailing)


def _wrap_vjp_with_input_hydration(rule_fn: VJPRuleCallable) -> VJPRuleCallable:
    """Wrap a `VJPRuleCallable` so `graph.input_specs` entries exist as `Input` nodes on backward graphs.

    Args:
        rule_fn: Underlying reverse-mode VJP rule callable.

    Returns:
        Wrapped `VJPRuleCallable` hydrating any missing `graph.input_specs` nodes prior to `rule_fn`.
    """

    def _hydrated_vjp(
        graph: LogicalGraph,
        node: LogicalNode,
        cotangent: str,
        /,
    ) -> Sequence[str | UnconnectedGradients | None] | str:
        """Hydrate missing `Input` nodes from `graph.input_specs` and delegate to `rule_fn`.

        Args:
            graph: Target backward `LogicalGraph`.
            node: Primal `LogicalNode` being differentiated.
            cotangent: Upstream cotangent node ID.

        Returns:
            Input adjoint sequence or node ID produced by `rule_fn`.
        """
        for inp_id, spec in graph.input_specs.items():
            if inp_id not in graph.nodes:
                graph.nodes[inp_id] = LogicalNode(
                    id=inp_id,
                    op_type="Input",
                    domain="ai.custom",
                    outputs=[inp_id],
                    shape_metadata=spec.shape,
                    dtype=spec.dtype,
                )
        return rule_fn(graph, node, cotangent)

    return _hydrated_vjp


_HYDRATED_VJP_MARKER: set[VJPRuleCallable] = set()


def _pax_reduce_sum_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Analytical reverse-mode VJP for `ReduceSum` / `Sum` supporting scalar, single-axis, and multi-axis `axes`.

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal `ReduceSum` or `Sum` `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        1-tuple `(grad_input,)` broadcasted to the primal operand shape.
    """
    inp_id = node.inputs[0]
    inp_shape = _lookup_graph_node_shape(graph, inp_id)
    attrs = node.attributes or {}
    keepdims = bool(attrs.get("keepdims", 0))
    raw_axes = attrs.get("axes", attrs.get("axis"))
    cur_id = cotangent

    if inp_shape is not None and len(inp_shape) > 0 and not keepdims:
        ndim = len(inp_shape)
        red_axes: list[int]
        if raw_axes is None:
            red_axes = list(range(ndim))
        elif isinstance(raw_axes, int) and not isinstance(raw_axes, bool):
            red_axes = [raw_axes + ndim if raw_axes < 0 else raw_axes]
        elif isinstance(raw_axes, (list, tuple)):
            red_axes = [
                (a + ndim if a < 0 else a)
                for a in raw_axes
                if isinstance(a, int) and not isinstance(a, bool)
            ]
        else:
            red_axes = []

        if red_axes:
            red_set = set(red_axes)
            unsq_shape = tuple(1 if ax in red_set else inp_shape[ax] for ax in range(ndim))
            cur_id = _emit_pax_vjp_node(
                graph,
                "Reshape",
                [cur_id],
                attrs={"shape": list(unsq_shape)},
                shape_meta=unsq_shape,
            )

    zero_c = _emit_pax_vjp_node(
        graph,
        "Constant",
        [],
        attrs={"value": 0.0},
        shape_meta=(),
    )
    zeros_inp = _emit_pax_vjp_node(
        graph,
        "Mul",
        [inp_id, zero_c],
        shape_meta=inp_shape,
    )
    grad_inp = _emit_pax_vjp_node(
        graph,
        "Add",
        [zeros_inp, cur_id],
        shape_meta=inp_shape,
    )
    return (grad_inp,)


def _pax_piecewise_constant_vjp(
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
) -> tuple[str | UnconnectedGradients, ...]:
    """Return zero gradients for piecewise-constant operations (`ConstantOfShape`, comparisons, boolean masks).

    Args:
        graph: Target reverse-mode `LogicalGraph`.
        node: Primal piecewise-constant `LogicalNode`.
        cotangent: Upstream cotangent node ID.

    Returns:
        Tuple of `UnconnectedGradients.ZERO` entries matching `len(node.inputs)`.
    """
    _ = (graph, cotangent)
    return tuple(UnconnectedGradients.ZERO for _ in node.inputs)


def ensure_pax_vjp_registrations() -> tuple[str, ...]:
    """Idempotently register analytical VJPs for `ReduceSum`, `Where`, `Concat`, `Concatenate`, `Pad`, and `ConstantOfShape`.

    Returns:
        Tuple of canonical op names ensured in the compiler VJP registry.
    """
    _ = (_compiler_ad_bootstrap, _optax_ad_bootstrap)
    rules: tuple[tuple[str, VJPRuleCallable], ...] = (
        ("ReduceSum", _pax_reduce_sum_vjp),
        ("Sum", _pax_reduce_sum_vjp),
        ("Where", _pax_where_vjp),
        ("Concat", _pax_concat_vjp),
        ("Concatenate", _pax_concat_vjp),
        ("Pad", _pax_pad_vjp),
        ("ConstantOfShape", _pax_piecewise_constant_vjp),
    )
    for op_name, rule_fn in rules:
        _VJP_REGISTRY[op_name] = rule_fn
        register_differentiable_op_witness(op_name, vjp_rule=rule_fn)

    for reg_op, existing_fn in list(_VJP_REGISTRY.items()):
        if existing_fn not in _HYDRATED_VJP_MARKER:
            wrapped_fn = _wrap_vjp_with_input_hydration(existing_fn)
            _HYDRATED_VJP_MARKER.add(wrapped_fn)
            _VJP_REGISTRY[reg_op] = wrapped_fn
            register_differentiable_op_witness(reg_op, vjp_rule=wrapped_fn)
    return ("Where", "Concat", "Concatenate", "Pad")


_REGISTERED_PAX_VJP_OPS: tuple[str, ...] = ensure_pax_vjp_registrations()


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
    "FLOAT_EQ",
    "FLOAT_HASH",
    "FLOAT_ORD",
    "FLOAT_SUM_MONOID",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FROZEN_TENSOR_ARCHIVE_CODEC",
    "FROZEN_TENSOR_ARCHIVE_EQ",
    "LAYER_ENDOMORPHISM_MONOID",
    "LogicalAxis",
    "LogicalMesh",
    "PARAMETER_ARCHIVE_CODEC",
    "PARAMETER_ARCHIVE_JSON_CODEC",
    "PAX_TENSOR_PRETTY",
    "PartitionSpec",
    "SHARDING_EQ",
    "SHARDING_HASH",
    "SHARDING_LATTICE",
    "SHARDING_MONOID",
    "SHARDING_PRETTY",
    "ShardingLatticeElem",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "Tier0PyTreeNodeTypeclass",
    "TreeDef",
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "FrozenLogicalGraph",
    "FrozenTensorArchive",
    "ProvenGraph",
    "TensorEndoFn",
    "compile_verified_pax_graph",
    "ensure_pax_pytree_registrations",
    "ensure_pax_vjp_registrations",
    "freeze_pax_graph",
    "optimize_proven_pax_graph",
    "params_to_frozen_archive",
    "prove_pax_graph_acyclic",
    "pytree_fold_map",
    "pytree_leaves_all",
    "pytree_leaves_any",
    "pytree_leaves_sum",
    "tuple_eq",
    "tuple_hash_witness",
    "tuple_ord",
    "upgrade_pax_graph_schema",
    "upgrade_pax_graph_sharding",
]
