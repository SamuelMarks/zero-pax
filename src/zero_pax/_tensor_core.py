"""Compiler-backed Tensor engine, dtypes, indexing, zero-jax bridges, and canonical IR tracing."""

from __future__ import annotations

import array as _py_array
import contextlib
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import BuiltinFunctionType, EllipsisType, FunctionType, MethodType
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import ml_switcheroo_compiler.ops as _cops
from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.core.dtype import DType as CompilerCoreDType
from ml_switcheroo_compiler.core.shape import OpValue, is_traced_data
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops.distributed_ops import broadcast_to as _compiler_broadcast_to
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.ops.shape.indexing import take as _compiler_take
from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state
from ml_switcheroo_compiler.verification import EagerExecutionScope
from ml_switcheroo_ir import (
    AttributeValue,
    Err,
    LogicalGraph,
    LogicalNode,
    Ok,
    Result,
    TensorSpec,
)
from ml_switcheroo_ir.types import DType
from zero_jax.numpy import ndarray as JaxArray

from zero_pax._errors import (
    DTypeResolutionDomainFault,
    IndexSpecDomainFault,
    ShapeBroadcastDomainFault,
    ZeroPaxDomainError,
    raise_pax_boundary,
    raise_pax_domain_error,
)

_compiler_config.eager_mode = True

Scalar: TypeAlias = int | float | bool
_R_co = TypeVar("_R_co", covariant=True)
_ElemT = TypeVar("_ElemT")


@runtime_checkable
class SliceProtocol(Protocol):
    """Structural protocol representing a Python `slice` object without implicit `Any` parameters."""

    def indices(self, length: int) -> tuple[int, int, int]:
        """Compute concrete `(start, stop, step)` bounds for a sequence of `length`.

        Args:
            length: Target axis dimension length.

        Returns:
            Concrete `(start, stop, step)` integer triple.
        """


@runtime_checkable
class ToListProtocol(Protocol):
    """Protocol for external array-like objects exposing `.tolist()` and `.shape`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the tuple of array dimensions.

        Returns:
            Shape tuple of ints.
        """

    def tolist(self) -> NestedSequence:
        """Convert the array into nested Python lists or a scalar.

        Returns:
            Nested Python list or scalar value.
        """


@runtime_checkable
class VariadicCallableProtocol(Protocol):
    """Protocol for callables accepting arbitrary `TensorOrScalar` arguments."""

    def __call__(self, *args: TensorOrScalar, **kwargs: TensorOrScalar) -> TensorOrScalar:
        """Invoke the callable.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Computed result.
        """


@runtime_checkable
class TypedVariadicCallable(Protocol[_R_co]):
    """Generic protocol for callables accepting arbitrary `TensorOrScalar` arguments and returning `_R_co`."""

    def __call__(self, *args: TensorOrScalar, **kwargs: TensorOrScalar) -> _R_co:
        """Invoke the callable.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Computed result of type `_R_co`.
        """


NestedSequence: TypeAlias = (
    Scalar
    | Sequence[Scalar]
    | Sequence[Sequence[Scalar]]
    | Sequence[Sequence[Sequence[Scalar]]]
    | Sequence[Sequence[Sequence[Sequence[Scalar]]]]
    | Sequence[Sequence[Sequence[Sequence[Sequence[Scalar]]]]]
    | Sequence[Sequence[Sequence[Sequence[Sequence[Sequence[Scalar]]]]]]
)
SliceAtom: TypeAlias = SliceProtocol

_LAST_TRACED_GRAPH: LogicalGraph = LogicalGraph(name="ZeroPaxGraph")
_PENDING_GRAPH_NAME: str = "ZeroPaxGraph"
_MANUAL_TRACE_ACTIVE: bool = False
_INPUT_COUNTER: int = 0

pi: float = math.pi
inf: float = math.inf
nan: float = math.nan

_INTEGER_DTYPES: frozenset[DType] = frozenset(
    {
        DType.int64,
        DType.int32,
        DType.int16,
        DType.int8,
        DType.uint64,
        DType.uint32,
        DType.uint16,
        DType.uint8,
        DType.int4,
        DType.uint4,
        DType.int2,
        DType.qint8,
        DType.quint8,
        DType.qint4,
    }
)

_DTYPE_BY_NAME: Mapping[str, DType] = {member.value: member for member in DType}
_DTYPE_ALIASES: Mapping[str, DType] = {
    "float": DType.float32,
    "fp32": DType.float32,
    "fp16": DType.float16,
    "bf16": DType.bfloat16,
    "double": DType.float64,
    "int": DType.int32,
    "bool_": DType.bool,
}

_IR_TO_COMPILER_DTYPE: Mapping[DType, CompilerCoreDType] = {
    DType.float64: CompilerCoreDType.float64,
    DType.float32: CompilerCoreDType.float32,
    DType.float16: CompilerCoreDType.float16,
    DType.bfloat16: CompilerCoreDType.bfloat16,
    DType.int64: CompilerCoreDType.int64,
    DType.int32: CompilerCoreDType.int32,
    DType.int16: CompilerCoreDType.int16,
    DType.int8: CompilerCoreDType.int8,
    DType.uint64: CompilerCoreDType.uint64,
    DType.uint32: CompilerCoreDType.uint32,
    DType.uint16: CompilerCoreDType.uint16,
    DType.uint8: CompilerCoreDType.uint8,
    DType.bool: CompilerCoreDType.bool,
}

_DTYPE_TO_ONNX_ELEM_CODE: Mapping[CompilerCoreDType, int] = {
    CompilerCoreDType.float32: 1,
    CompilerCoreDType.uint8: 2,
    CompilerCoreDType.int8: 3,
    CompilerCoreDType.uint16: 4,
    CompilerCoreDType.int16: 5,
    CompilerCoreDType.int32: 6,
    CompilerCoreDType.int64: 7,
    CompilerCoreDType.bool: 9,
    CompilerCoreDType.float16: 10,
    CompilerCoreDType.float64: 11,
    CompilerCoreDType.uint32: 12,
    CompilerCoreDType.uint64: 13,
    CompilerCoreDType.bfloat16: 16,
}


def _to_compiler_dtype(dtype: DType) -> CompilerCoreDType:
    """Map an `ml_switcheroo_ir.DType` to a supported `ml_switcheroo_compiler.core.dtype.DType`.

    Args:
        dtype: Source IR `DType` enum member.

    Returns:
        Compiler core `DType` (`float32` fallback for non-standard storage dtypes).
    """
    if dtype == DType.bfloat16:
        return CompilerCoreDType.float32
    return _IR_TO_COMPILER_DTYPE.get(dtype, CompilerCoreDType.float32)


def _compiler_dtype_to_ir(comp_dt: CompilerCoreDType | str) -> DType:
    """Map a compiler core `DType` or dtype string back to `ml_switcheroo_ir.DType`.

    Args:
        comp_dt: Compiler `DType` enum or string name.

    Returns:
        Corresponding IR `DType` (`DType.float32` fallback).
    """
    raw = comp_dt.value if isinstance(comp_dt, CompilerCoreDType) else str(comp_dt)
    res = resolve_dtype_result(raw)
    if isinstance(res, Ok) and res.value is not None:
        return res.value
    return DType.float32


def _is_traced_call(*operands: CompilerTensor | ProxyTensor) -> bool:
    """Return `True` when compiler tracing is active or any operand wraps a `ProxyTensor`.

    Args:
        *operands: Compiler tensor or proxy operands.

    Returns:
        `True` when symbolic IR nodes should be emitted instead of eager execution.
    """
    if (not _compiler_config.eager_mode) or global_tracing_state.is_tracing:
        return True
    for op in operands:
        if isinstance(op, ProxyTensor):
            return True
        if isinstance(op.data, ProxyTensor) or is_traced_data(op.data):
            return True
    return False


def is_traced_tensor(tensor: Tensor) -> bool:
    """Return `True` if `tensor` wraps a symbolic `ProxyTensor` or tracing is currently active.

    Args:
        tensor: `zero_pax.Tensor` to inspect.

    Returns:
        `True` when `tensor` is symbolically traced.
    """
    return _is_traced_call(tensor._compiler_tensor)


def _emit_canonical_node(
    op_type: str,
    operands: Sequence[CompilerTensor],
    attrs: Mapping[str, OpValue],
    out_shape: tuple[int, ...],
    out_dtype: CompilerCoreDType,
) -> CompilerTensor:
    """Emit a canonical `LogicalNode` into `global_tracing_state` and wrap its `ProxyTensor`.

    Args:
        op_type: Canonical IR/ONNX operation name.
        operands: Positional input `CompilerTensor` operands.
        attrs: Operator attribute mapping.
        out_shape: Concrete output tensor shape tuple.
        out_dtype: Output compiler `DType`.

    Returns:
        `CompilerTensor` wrapping the newly recorded `ProxyTensor`.
    """
    input_ids, _, first_tensor = TracingNodeBuilder.extract_proxy_inputs(list(operands))
    flat_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in input_ids]
    out_id = TracingNodeBuilder.create_tracing_logical_node(
        op_type,
        flat_ids,
        dict(attrs),
        out_shape,
    )
    dev = first_tensor.device if first_tensor is not None else None
    proxy = ProxyTensor(id=out_id, shape=out_shape, dtype=out_dtype.value)
    return CompilerTensor(
        data=proxy,
        config=CompilerTensorConfig(shape=out_shape, dtype=out_dtype, device=dev),
    )


@contextlib.contextmanager
def eager_execution_scope() -> Iterator[None]:
    """Temporarily execute compiler tensor construction eagerly even while graph tracing is active.

    Yields:
        `None` inside an isolated eager execution context.
    """
    prev_eager = _compiler_config.eager_mode
    prev_tracing = global_tracing_state.is_tracing
    _compiler_config.eager_mode = True
    global_tracing_state.is_tracing = False
    try:
        with EagerExecutionScope(True):
            yield
    finally:
        global_tracing_state.is_tracing = prev_tracing
        _compiler_config.eager_mode = prev_eager


def resolve_dtype_result(dtype: DType | str | None) -> Result[ZeroPaxDomainError, DType | None]:
    """Resolve an optional `DType` or string name into a total `Result` over `ml_switcheroo_ir.DType`.

    Args:
        dtype: Optional `DType` enum or string name (e.g. `'float32'`, `'bfloat16'`).

    Returns:
        `Ok(DType | None)` on valid dtype tokens, or `Err(DTypeResolutionDomainFault)`.
    """
    if dtype is None:
        return Ok(None)
    if isinstance(dtype, DType):
        return Ok(dtype)
    normalized = dtype.strip().lower().removeprefix("dtype.")
    if normalized in _DTYPE_BY_NAME:
        return Ok(_DTYPE_BY_NAME[normalized])
    if normalized in _DTYPE_ALIASES:
        return Ok(_DTYPE_ALIASES[normalized])
    return Err(
        DTypeResolutionDomainFault(
            raw_dtype=dtype,
            detail=f"Unsupported dtype: {dtype!r}",
        )
    )


def resolve_dtype(dtype: DType | str | None) -> DType | None:
    """Resolve an optional `DType` or string name into an `ml_switcheroo_ir` `DType`.

    Args:
        dtype: Optional `DType` enum or string name (e.g. `'float32'`, `'bfloat16'`).

    Returns:
        Resolved `DType` enum member, or `None` if `dtype` is `None`.
    """
    return raise_pax_boundary(resolve_dtype_result(dtype))


def set_eager_mode(enabled: bool = True) -> bool:
    """Synchronize eager execution mode with `ml_switcheroo_compiler` config and `global_tracing_state`.

    Args:
        enabled: Whether eager execution should be active (`False` starts graph tracing).

    Returns:
        Updated boolean eager mode state.
    """
    global _LAST_TRACED_GRAPH, _MANUAL_TRACE_ACTIVE
    if enabled:
        if _MANUAL_TRACE_ACTIVE and global_tracing_state.is_tracing:
            stopped = global_tracing_state.stop_tracing()
            _LAST_TRACED_GRAPH = stopped if stopped is not None else _LAST_TRACED_GRAPH
        _MANUAL_TRACE_ACTIVE = False
        _compiler_config.eager_mode = True
        return True
    _compiler_config.eager_mode = False
    if not global_tracing_state.is_tracing:
        _LAST_TRACED_GRAPH = global_tracing_state.start_tracing(name=_PENDING_GRAPH_NAME)
        _MANUAL_TRACE_ACTIVE = True
    return False


def get_eager_mode() -> bool:
    """Return whether eager execution mode is currently active in `ml_switcheroo_compiler`.

    Returns:
        `True` if eager mode is active, `False` if graph tracing is active.
    """
    return bool(_compiler_config.eager_mode and not global_tracing_state.is_tracing)


def get_active_graph() -> LogicalGraph:
    """Return the active (or most recently traced) `ml_switcheroo_ir.LogicalGraph`.

    Returns:
        Active `LogicalGraph` instance from `global_tracing_state`.
    """
    active = global_tracing_state.active_graph
    return active if active is not None else _LAST_TRACED_GRAPH


def reset_active_graph(name: str = "ZeroPaxGraph") -> LogicalGraph:
    """Reset the active `ml_switcheroo_ir.LogicalGraph` trace synchronized with `global_tracing_state`.

    Args:
        name: Name for the newly initialized `LogicalGraph`.

    Returns:
        Freshly initialized `LogicalGraph`.
    """
    global _INPUT_COUNTER, _LAST_TRACED_GRAPH, _MANUAL_TRACE_ACTIVE, _PENDING_GRAPH_NAME
    _PENDING_GRAPH_NAME = name
    _INPUT_COUNTER = 0
    if global_tracing_state.is_tracing:
        _ = global_tracing_state.stop_tracing()
        started = global_tracing_state.start_tracing(name=name)
        _MANUAL_TRACE_ACTIVE = True
        _LAST_TRACED_GRAPH = started
        return started
    _LAST_TRACED_GRAPH = LogicalGraph(name=name)
    return _LAST_TRACED_GRAPH


def register_graph_input(
    tensor: Tensor,
    name: str | None = None,
    metadata: Mapping[str, AttributeValue] | None = None,
) -> Tensor:
    """Register `tensor` as an `Input` node in `global_tracing_state` when tracing is active.

    Args:
        tensor: Parameter or input `Tensor` to register.
        name: Optional symbolic name for the parameter/input node.
        metadata: Optional sharding or layer metadata attributes to attach to the node.

    Returns:
        `Tensor` backed by a symbolic `Input` `ProxyTensor` when tracing, or `tensor` unchanged in eager mode.
    """
    global _INPUT_COUNTER
    if get_eager_mode():
        return tensor
    active = global_tracing_state.active_graph
    raw_data = tensor._compiler_tensor.data
    if isinstance(raw_data, ProxyTensor):
        if metadata and active is not None and raw_data.id in active.nodes:
            existing_node = active.nodes[raw_data.id]
            for k, v in metadata.items():
                existing_node.attributes[k] = v
        return tensor
    if not _MANUAL_TRACE_ACTIVE or active is None:
        return tensor
    if tensor._node_id is not None and tensor._node_id in active.nodes:
        existing_id = tensor._node_id
        if metadata:
            existing_node = active.nodes[existing_id]
            for k, v in metadata.items():
                existing_node.attributes[k] = v
        comp_dt = _to_compiler_dtype(tensor.dtype)
        existing_proxy = ProxyTensor(id=existing_id, shape=tensor.shape, dtype=comp_dt.value)
        return Tensor.from_compiler_tensor(existing_proxy, dtype=tensor.dtype)

    _INPUT_COUNTER += 1
    clean_name = name.replace("/", "_") if name else "param"
    in_nid = f"input_{clean_name}_{_INPUT_COUNTER}"
    in_spec = TensorSpec(shape=tensor.shape, dtype=tensor.dtype)
    in_node = LogicalNode(
        id=in_nid,
        op_type="Input",
        attributes=dict(metadata) if metadata else {},
        outputs=[in_nid],
        shape_metadata=tensor.shape,
        dtype=tensor.dtype,
        output_specs=[in_spec],
    )
    global_tracing_state.add_node(in_node)
    active.inputs.append(in_nid)
    active.input_specs[in_nid] = in_spec
    tensor._node_id = in_nid
    comp_dt = _to_compiler_dtype(tensor.dtype)
    proxy = ProxyTensor(id=in_nid, shape=tensor.shape, dtype=comp_dt.value)
    return Tensor.from_compiler_tensor(proxy, dtype=tensor.dtype)


def _coerce_flat_for_dtype(flat: Sequence[float], dtype: DType) -> tuple[float, ...]:
    """Coerce numeric elements according to target `dtype` (truncating integers and booleans).

    Args:
        flat: Sequence of numeric values.
        dtype: Target `DType`.

    Returns:
        Tuple of coerced float values.
    """
    if dtype == DType.bool:
        return tuple(1.0 if float(v) != 0.0 else 0.0 for v in flat)
    if dtype in _INTEGER_DTYPES:
        return tuple(float(int(float(v))) if math.isfinite(float(v)) else 0.0 for v in flat)
    return tuple(float(v) for v in flat)


def _int_max(a: int, b: int) -> int:
    """Return the larger of two integers `a` and `b`.

    Args:
        a: First integer.
        b: Second integer.

    Returns:
        Larger integer.
    """
    return a if a >= b else b


def _int_sum(vals: Iterable[int]) -> int:
    """Sum an iterable of ints into an `int`.

    Args:
        vals: Iterable of integers.

    Returns:
        Summed integer value.
    """
    acc = 0
    for v in vals:
        acc += v
    return acc


def _shape_size(shape: tuple[int, ...]) -> int:
    """Compute the total number of elements for `shape`.

    Args:
        shape: Tuple of non-negative dimension sizes.

    Returns:
        Product of all dimensions in `shape` (`1` for `()`).
    """
    total = 1
    for dim in shape:
        total *= dim
    return total


def _compute_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute row-major C-contiguous strides for `shape`.

    Args:
        shape: Tuple of dimension sizes.

    Returns:
        Tuple of element strides for each axis.
    """
    ndim = len(shape)
    if ndim == 0:
        return ()
    strides: list[int] = [1] * ndim
    running = 1
    for idx in range(ndim - 1, -1, -1):
        strides[idx] = running
        running *= _int_max(1, shape[idx])
    return tuple(strides)


def broadcast_shapes_result(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> Result[ZeroPaxDomainError, tuple[int, ...]]:
    """Compute the broadcasted shape of `shape_a` and `shape_b` as a total `Result`.

    Args:
        shape_a: First shape tuple.
        shape_b: Second shape tuple.

    Returns:
        `Ok(broadcast_shape)` or `Err(ShapeBroadcastDomainFault)`.
    """
    len_a = len(shape_a)
    len_b = len(shape_b)
    max_len = _int_max(len_a, len_b)
    padded_a = (1,) * (max_len - len_a) + shape_a
    padded_b = (1,) * (max_len - len_b) + shape_b
    result: list[int] = []
    for dim_a, dim_b in zip(padded_a, padded_b, strict=True):
        if dim_a == dim_b:
            result.append(dim_a)
        elif dim_a == 1:
            result.append(dim_b)
        elif dim_b == 1:
            result.append(dim_a)
        else:
            return Err(
                ShapeBroadcastDomainFault(
                    lhs_shape=shape_a,
                    rhs_shape=shape_b,
                    operation="broadcast_shapes",
                    detail=(
                        f"Operands could not be broadcast together with shapes {shape_a} {shape_b}"
                    ),
                )
            )
    return Ok(tuple(result))


def _broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    """Compute the broadcasted shape of `shape_a` and `shape_b` under NumPy rules.

    Args:
        shape_a: First shape tuple.
        shape_b: Second shape tuple.

    Returns:
        Broadcasted shape tuple.
    """
    return raise_pax_boundary(broadcast_shapes_result(shape_a, shape_b))


def _validate_broadcast_target(src_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> None:
    """Validate that `src_shape` can broadcast to `target_shape`, raising `ShapeBroadcastDomainFault` otherwise.

    Args:
        src_shape: Source tensor shape tuple.
        target_shape: Target tensor shape tuple.
    """
    ndim_target = len(target_shape)
    ndim_src = len(src_shape)
    if ndim_src > ndim_target:
        raise_pax_domain_error(
            ShapeBroadcastDomainFault(
                lhs_shape=src_shape,
                rhs_shape=target_shape,
                operation="broadcast_to",
                detail=f"Cannot broadcast shape {src_shape} to smaller rank {target_shape}",
            )
        )
    padded_src = (1,) * (ndim_target - ndim_src) + src_shape
    for s_dim, t_dim in zip(padded_src, target_shape, strict=True):
        if s_dim != t_dim and s_dim != 1:
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=src_shape,
                    rhs_shape=target_shape,
                    operation="broadcast_to",
                    detail=f"Cannot broadcast shape {src_shape} to {target_shape}",
                )
            )


def _broadcast_flat(tensor: Tensor, target_shape: tuple[int, ...]) -> tuple[float, ...]:
    """Broadcast `tensor` to `target_shape` via compiler ops and return its flat float tuple.

    Args:
        tensor: Source `Tensor`.
        target_shape: Target shape to broadcast into.

    Returns:
        Flat tuple of floats of length `_shape_size(target_shape)`.
    """
    _validate_broadcast_target(tensor.shape, target_shape)
    if _shape_size(target_shape) == 0:
        return ()
    bcast_ct = ensure_tensor(_compiler_broadcast_to(tensor._compiler_tensor, target_shape))
    return Tensor.from_compiler_tensor(bcast_ct, dtype=tensor.dtype).flat_data


def _flatten_raw_sequence(val: OpValue | NestedSequence) -> list[float]:
    """Recursively flatten a backend scalar or nested Python sequence into a list of floats.

    Args:
        val: Scalar or nested list/tuple returned by `.tolist()`.

    Returns:
        Flat list of float values.
    """
    if isinstance(val, (list, tuple)):
        acc: list[float] = []
        for item in val:
            acc.extend(_flatten_raw_sequence(item))
        return acc
    return [float(val)] if isinstance(val, (int, float, bool)) else [0.0]


def _flatten_nested(val: TensorOrScalar) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Flatten a scalar, nested sequence, or eager tensor/array into `(flat_tuple, shape)`.

    Args:
        val: Input tensor, scalar, `JaxArray`, external array, or nested sequence.

    Returns:
        Pair `(flat_floats, shape_tuple)`.
    """
    if isinstance(val, (Tensor, JaxArray, CompilerTensor, ProxyTensor)):
        if isinstance(val, Tensor):
            wrapped_t = val
        elif isinstance(val, JaxArray):
            wrapped_t = Tensor.from_jax(val)
        else:
            wrapped_t = Tensor.from_compiler_tensor(val)
        if is_traced_tensor(wrapped_t):
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=wrapped_t.shape,
                    rhs_shape=(),
                    operation="_flatten_nested",
                    detail="Cannot flatten a traced symbolic tensor or ProxyTensor to host floats.",
                )
            )
        return wrapped_t.flat_data, wrapped_t.shape
    if isinstance(val, (int, float, bool)):
        return (float(val),), ()
    if isinstance(val, ToListProtocol):
        nested = val.tolist()
        flat_vals = tuple(_flatten_raw_sequence(nested))
        return flat_vals, tuple(int(d) for d in val.shape)
    if val is None or isinstance(val, (str, DType, Mapping)) or callable(val):
        return (0.0,), ()

    seq_items = list(val)
    if not seq_items:
        return (), (0,)
    first_flat, first_sub_shape = _flatten_nested(seq_items[0])
    combined: list[float] = list(first_flat)
    for item in seq_items[1:]:
        sub_flat, _ = _flatten_nested(item)
        combined.extend(sub_flat)
    return tuple(combined), (len(seq_items),) + first_sub_shape


def _chunk_sequence(items: Sequence[_ElemT], width: int) -> list[list[_ElemT]]:
    """Partition `items` into contiguous sublists of length `width`.

    Args:
        items: Flat sequence of elements to partition.
        width: Target sublist width.

    Returns:
        List of `list[_ElemT]` chunks.
    """
    if width <= 0:
        return []
    count = len(items) // width
    return [list(items[i * width : (i + 1) * width]) for i in range(count)]


def _unflatten_nested(
    flat: tuple[float, ...],
    shape: tuple[int, ...],
    dtype: DType = DType.float32,
) -> NestedSequence:
    """Reconstruct nested Python lists (or a scalar for 0D) from `flat`, `shape`, and `dtype`.

    Args:
        flat: Flat tuple of float elements.
        shape: Shape tuple.
        dtype: Data type controlling scalar representation (`bool`, `int`, or `float`).

    Returns:
        Scalar if `shape == ()`, otherwise nested list of elements matching `dtype`.
    """
    total = _shape_size(shape)
    if dtype == DType.bool:
        scalars: list[Scalar] = [bool(v != 0.0) for v in flat[:total]]
        zero_scalar: Scalar = False
    elif dtype in _INTEGER_DTYPES:
        scalars = [int(v) for v in flat[:total]]
        zero_scalar = 0
    else:
        scalars = list(flat[:total])
        zero_scalar = 0.0

    rank = len(shape)
    if rank == 0:
        return scalars[0] if scalars else zero_scalar
    if rank == 1:
        return scalars
    if total == 0:
        return [[] for _ in range(shape[0])] if (rank == 2 and shape[-1] == 0) else []
    lvl2 = _chunk_sequence(scalars, shape[-1])
    if rank == 2:
        return lvl2
    lvl3 = _chunk_sequence(lvl2, shape[-2])
    if rank == 3:
        return lvl3
    lvl4 = _chunk_sequence(lvl3, shape[-3])
    if rank == 4:
        return lvl4
    lvl5 = _chunk_sequence(lvl4, shape[-4])
    if rank == 5:
        return lvl5
    return _chunk_sequence(lvl5, shape[-5])


def _create_compiler_tensor_from_flat(
    flat: Sequence[float],
    shape: tuple[int, ...],
    dtype: DType,
) -> CompilerTensor:
    """Construct a `CompilerTensor` from flat row-major numeric values via `ml_switcheroo_compiler.ops`.

    Args:
        flat: Sequence of numeric values.
        shape: Concrete tensor shape tuple.
        dtype: Target `ml_switcheroo_ir.DType`.

    Returns:
        Constructed `CompilerTensor` (or symbolic `Constant` `ProxyTensor` when tracing).
    """
    comp_dt = _to_compiler_dtype(dtype)
    coerced = _coerce_flat_for_dtype(flat, dtype)
    total = _shape_size(shape)
    if dtype == DType.bool:
        typed_vals: list[bool] | list[int] | list[float] = [bool(v != 0.0) for v in coerced[:total]]
    elif dtype in _INTEGER_DTYPES:
        typed_vals = [int(v) for v in coerced[:total]]
    else:
        typed_vals = list(coerced[:total])

    if _is_traced_call():
        payload: OpValue
        if total == 0:
            payload = []
        elif shape == ():
            payload = typed_vals[0] if typed_vals else 0.0
        else:
            payload = typed_vals
        cid = TracingNodeBuilder.create_constant_node(payload, shape)
        proxy = ProxyTensor(id=cid, shape=shape, dtype=comp_dt.value)
        return CompilerTensor(
            data=proxy,
            config=CompilerTensorConfig(shape=shape, dtype=comp_dt),
        )

    if total == 0:
        return ensure_tensor(_cops.zeros(shape=shape, dtype=comp_dt))
    if shape == ():
        scalar_val: Scalar = typed_vals[0] if typed_vals else 0.0
        return ensure_tensor(_cops.array(scalar_val, dtype=comp_dt))
    arr_1d = ensure_tensor(_cops.array(typed_vals, dtype=comp_dt))
    if len(shape) == 1:
        return arr_1d
    return ensure_tensor(EagerEvaluator.evaluate("Reshape", arr_1d, shape))


def _cast_compiler_tensor(ct: CompilerTensor, target_dtype: DType) -> CompilerTensor:
    """Cast `ct` to `target_dtype` via eager compiler `cast` or canonical ONNX `Cast` when tracing.

    Args:
        ct: Source `CompilerTensor`.
        target_dtype: Target `ml_switcheroo_ir.DType`.

    Returns:
        Cast `CompilerTensor`.
    """
    comp_dt = _to_compiler_dtype(target_dtype)
    if ct.dtype == comp_dt:
        return ct
    if not _is_traced_call(ct):
        return ensure_tensor(EagerEvaluator.evaluate("Cast", ct, dtype=comp_dt))
    out_shape = tuple(int(d) if isinstance(d, int) else 1 for d in ct.shape)
    if ct.dtype == CompilerCoreDType.bool and comp_dt in (
        CompilerCoreDType.float32,
        CompilerCoreDType.float64,
        CompilerCoreDType.float16,
    ):
        one_ct = _create_compiler_tensor_from_flat((1.0,), (), target_dtype)
        zero_ct = _create_compiler_tensor_from_flat((0.0,), (), target_dtype)
        return _emit_canonical_node("Where", [ct, one_ct, zero_ct], {}, out_shape, comp_dt)
    to_code = _DTYPE_TO_ONNX_ELEM_CODE.get(comp_dt, 1)
    return _emit_canonical_node("Cast", [ct], {"to": to_code}, out_shape, comp_dt)


def _promote_dtypes(dtype_a: DType, dtype_b: DType) -> DType:
    """Promote two `DType` values under standard numeric promotion rules.

    Args:
        dtype_a: Left operand `DType`.
        dtype_b: Right operand `DType`.

    Returns:
        Promoted `DType`.
    """
    if dtype_a == dtype_b:
        return dtype_a
    if dtype_a == DType.float64 or dtype_b == DType.float64:
        return DType.float64
    if dtype_a in (DType.float32, DType.float16, DType.bfloat16):
        return dtype_a
    if dtype_b in (DType.float32, DType.float16, DType.bfloat16):
        return dtype_b
    if dtype_a == DType.bool:
        return dtype_b
    if dtype_b == DType.bool:
        return dtype_a
    return DType.float32


def _prepare_binary_operands(
    a: TensorOrScalar,
    b: TensorOrScalar,
) -> tuple[CompilerTensor, CompilerTensor, tuple[int, ...], DType]:
    """Convert, validate broadcast compatibility, and dtype-align binary operands `a` and `b`.

    Args:
        a: Left operand.
        b: Right operand.

    Returns:
        Quadruple `(ct_a, ct_b, broadcast_shape, promoted_dtype)`.
    """
    if (
        isinstance(a, Tensor)
        and a.dtype in _INTEGER_DTYPES
        and isinstance(b, int)
        and not isinstance(b, bool)
    ):
        ta = asarray(a)
        tb = asarray(b, dtype=ta.dtype)
    elif (
        isinstance(b, Tensor)
        and b.dtype in _INTEGER_DTYPES
        and isinstance(a, int)
        and not isinstance(a, bool)
    ):
        tb = asarray(b)
        ta = asarray(a, dtype=tb.dtype)
    else:
        ta = asarray(a)
        tb = asarray(b)
    out_shape = _broadcast_shapes(ta.shape, tb.shape)
    out_dtype = _promote_dtypes(ta.dtype, tb.dtype)
    ct_a = _cast_compiler_tensor(ta._compiler_tensor, out_dtype)
    ct_b = _cast_compiler_tensor(tb._compiler_tensor, out_dtype)
    return ct_a, ct_b, out_shape, out_dtype


def _dispatch_binary_arith(
    onnx_op: str,
    eager_fn: Callable[[CompilerTensor, CompilerTensor], OpValue],
    a: TensorOrScalar,
    b: TensorOrScalar,
    *,
    force_float: bool = False,
) -> Tensor:
    """Dispatch binary arithmetic via `eager_fn` in eager mode or canonical ONNX `onnx_op` when tracing.

    Args:
        onnx_op: Canonical ONNX operator name (`'Add'`, `'Sub'`, `'Mul'`, `'Div'`, `'Pow'`).
        eager_fn: Eager `ml_switcheroo_compiler.ops` callable.
        a: Left operand.
        b: Right operand.
        force_float: Whether integer/boolean operands promote to floating-point (`True` for division).

    Returns:
        Result `Tensor`.
    """
    ct_a, ct_b, out_shape, out_dt = _prepare_binary_operands(a, b)
    if force_float and out_dt not in (DType.float64, DType.float16, DType.bfloat16):
        out_dt = DType.float32
        ct_a = _cast_compiler_tensor(ct_a, out_dt)
        ct_b = _cast_compiler_tensor(ct_b, out_dt)
    if not _is_traced_call(ct_a, ct_b):
        return Tensor.from_compiler_tensor(ensure_tensor(eager_fn(ct_a, ct_b)), dtype=out_dt)
    traced_ct = _emit_canonical_node(
        onnx_op,
        [ct_a, ct_b],
        {},
        out_shape,
        _to_compiler_dtype(out_dt),
    )
    return Tensor.from_compiler_tensor(traced_ct, dtype=out_dt)


class Tensor:
    """Multi-dimensional tensor backed directly by `ml_switcheroo_compiler.core.tensor.Tensor`."""

    def __init__(
        self,
        flat: Sequence[float] = (),
        shape: tuple[int, ...] = (),
        dtype: DType | None = None,
        node_id: str | None = None,
        *,
        _compiler_tensor: CompilerTensor | None = None,
    ) -> None:
        """Initialize a `Tensor` wrapping a `CompilerTensor` or constructing one via compiler ops.

        Args:
            flat: Sequence of numeric values of length `_shape_size(shape)` when `_compiler_tensor` is `None`.
            shape: Tuple of integer dimension sizes when `_compiler_tensor` is `None`.
            dtype: Optional `ml_switcheroo_ir.DType` (defaults to `DType.float32`).
            node_id: Optional `LogicalNode` identifier override.
            _compiler_tensor: Optional direct `CompilerTensor` payload wrapped with zero copies.
        """
        if _compiler_tensor is not None:
            self._compiler_tensor: CompilerTensor = _compiler_tensor
            self._shape: tuple[int, ...] = tuple(
                int(d) if isinstance(d, int) else 1 for d in _compiler_tensor.shape
            )
            self._dtype: DType = (
                dtype if dtype is not None else _compiler_dtype_to_ir(_compiler_tensor.dtype)
            )
        else:
            self._shape = tuple(int(d) for d in shape)
            self._dtype = dtype if dtype is not None else DType.float32
            self._compiler_tensor = _create_compiler_tensor_from_flat(
                flat, self._shape, self._dtype
            )
        self._cached_flat: tuple[float, ...] | None = None
        self._cached_buf: _py_array.array[float] | None = None
        self._node_id: str | None = node_id

    @classmethod
    def from_compiler_tensor(
        cls,
        tensor: CompilerTensor | ProxyTensor,
        dtype: DType | None = None,
    ) -> Tensor:
        """Wrap a `ml_switcheroo_compiler.Tensor` or `ProxyTensor` in O(1) with zero `.tolist()` copies.

        Args:
            tensor: Source compiler `Tensor` or traced `ProxyTensor`.
            dtype: Optional explicit `ml_switcheroo_ir.DType` annotation.

        Returns:
            `zero_pax.Tensor` directly backed by `tensor`.
        """
        if isinstance(tensor, ProxyTensor):
            ir_dt = dtype if dtype is not None else _compiler_dtype_to_ir(tensor.dtype)
            comp_dt = _to_compiler_dtype(ir_dt)
            wrapped = CompilerTensor(
                data=tensor,
                config=CompilerTensorConfig(shape=tuple(tensor.shape), dtype=comp_dt),
            )
            return cls(_compiler_tensor=wrapped, dtype=ir_dt)
        ir_dt = dtype if dtype is not None else _compiler_dtype_to_ir(tensor.dtype)
        return cls(_compiler_tensor=tensor, dtype=ir_dt)

    @classmethod
    def from_jax(cls, array: JaxArray) -> Tensor:
        """Wrap a `zero_jax.numpy.ndarray` in O(1) with zero `.tolist()` copies, preserving `ProxyTensor`.

        Args:
            array: Source `zero_jax` array.

        Returns:
            `zero_pax.Tensor` sharing the underlying `CompilerTensor`.
        """
        dt_res = resolve_dtype_result(str(array.dtype))
        ir_dt = (
            dt_res.value if isinstance(dt_res, Ok) and dt_res.value is not None else DType.float32
        )
        return cls.from_compiler_tensor(ensure_tensor(array._tensor), dtype=ir_dt)

    def to_compiler_tensor(self) -> CompilerTensor:
        """Return the underlying `ml_switcheroo_compiler.Tensor` directly with zero copies.

        Returns:
            Underlying `CompilerTensor` preserving any active `ProxyTensor` handle.
        """
        return self._compiler_tensor

    def to_jax(self) -> JaxArray:
        """Wrap the underlying `CompilerTensor` in a `zero_jax.numpy.ndarray` with zero copies.

        Returns:
            `zero_jax` array backed by `self._compiler_tensor`.
        """
        return JaxArray(self._compiler_tensor)

    @property
    def node_id(self) -> str | None:
        """Return the `LogicalNode` identifier associated with this tensor when traced.

        Returns:
            Node identifier string or `None`.
        """
        raw_data = self._compiler_tensor.data
        if isinstance(raw_data, ProxyTensor):
            return str(raw_data.id)
        return self._node_id

    @property
    def flat_data(self) -> tuple[float, ...]:
        """Lazily materialize and return the flat row-major tuple of float values in eager mode.

        Returns:
            Tuple of floats.
        """
        if self._cached_flat is not None:
            return self._cached_flat
        if _shape_size(self._shape) == 0:
            self._cached_flat = ()
            return ()
        backend_arr = self._compiler_tensor.to_backend_array()
        raw_nested: OpValue | NestedSequence = (
            backend_arr.tolist() if isinstance(backend_arr, ToListProtocol) else backend_arr
        )
        extracted = _flatten_raw_sequence(raw_nested)
        coerced = _coerce_flat_for_dtype(extracted, self._dtype)
        self._cached_flat = coerced
        return coerced

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the tensor shape tuple.

        Returns:
            Tuple of dimension sizes.
        """
        return self._shape

    @property
    def ndim(self) -> int:
        """Return the number of tensor dimensions (rank).

        Returns:
            Integer rank `len(self._shape)`.
        """
        return len(self._shape)

    @property
    def size(self) -> int:
        """Return the total number of scalar elements in the tensor without materializing host buffers.

        Returns:
            Total element count.
        """
        return _shape_size(self._shape)

    @property
    def dtype(self) -> DType:
        """Return the `ml_switcheroo_ir` data type of the tensor.

        Returns:
            `DType` enum value.
        """
        return self._dtype

    @property
    def __array_interface__(
        self,
    ) -> dict[str, tuple[int, ...] | str | tuple[int, bool] | int]:
        """Lazily provide the Python array interface for test assertions without importing `numpy`.

        Returns:
            Array interface dictionary describing shape, `<f4` typestr, and buffer pointer.
        """
        if self._cached_buf is None:
            flat = self.flat_data
            self._cached_buf = _py_array.array("f", flat) if flat else _py_array.array("f", [0.0])
        return {
            "shape": self._shape,
            "typestr": "<f4",
            "data": (self._cached_buf.buffer_info()[0], False),
            "version": 3,
        }

    def tolist(self) -> NestedSequence:
        """Lazily convert the tensor to nested Python lists (or a scalar if 0D) in eager mode.

        Returns:
            Nested list of values or scalar matching `self.dtype`.
        """
        return _unflatten_nested(self.flat_data, self._shape, dtype=self._dtype)

    def astype(self, dtype: DType | str | None) -> Tensor:
        """Return a tensor cast to `dtype` via `ml_switcheroo_compiler.ops.cast`.

        Args:
            dtype: Target `DType` or string dtype name.

        Returns:
            Cast `Tensor` with resolved `dtype`.
        """
        target_dtype = resolve_dtype(dtype) or self._dtype
        if target_dtype == self._dtype and not _is_traced_call(self._compiler_tensor):
            return self
        cast_ct = _cast_compiler_tensor(self._compiler_tensor, target_dtype)
        return Tensor.from_compiler_tensor(cast_ct, dtype=target_dtype)

    def copy(self) -> Tensor:
        """Return a copy of the tensor via compiler identity multiplication/cast.

        Returns:
            Cloned `Tensor` with identical shape, dtype, and values.
        """
        copied_ct = _cast_compiler_tensor(self._compiler_tensor, self._dtype)
        return Tensor.from_compiler_tensor(copied_ct, dtype=self._dtype)

    @property
    def T(self) -> Tensor:
        """Return the reversed-axis transpose of the tensor.

        Returns:
            Transposed `Tensor`.
        """
        return transpose(self)

    def reshape(self, *newshape: int | Sequence[int]) -> Tensor:
        """Return a tensor with the same data reshaped to `newshape`.

        Args:
            *newshape: Target shape as positional integers or a single sequence of integers.

        Returns:
            Reshaped `Tensor`.
        """
        if len(newshape) == 1 and isinstance(newshape[0], Sequence):
            dims: Sequence[int] = newshape[0]
        else:
            dims = [int(str(d)) for d in newshape]
        return reshape(self, dims)

    def __float__(self) -> float:
        """Convert a 0D or single-element tensor to a Python `float` in eager mode.

        Returns:
            Scalar float value.
        """
        flat = self.flat_data
        return flat[0] if flat else 0.0

    def __int__(self) -> int:
        """Convert a 0D or single-element tensor to a Python `int` in eager mode.

        Returns:
            Scalar integer value.
        """
        flat = self.flat_data
        return int(flat[0]) if flat else 0

    def __bool__(self) -> bool:
        """Return True if any element in the tensor is non-zero in eager mode.

        Returns:
            Boolean truth value.
        """
        return any(v != 0.0 for v in self.flat_data)

    def __len__(self) -> int:
        """Return the size of the leading dimension.

        Returns:
            Leading dimension `self._shape[0]`.
        """
        if not self._shape:
            raise_pax_domain_error(
                IndexSpecDomainFault(
                    index_repr="len()",
                    shape=self._shape,
                    detail="len() of unsized 0D tensor",
                    is_type_error=True,
                )
            )
        return self._shape[0]

    def __iter__(self) -> Iterator[Tensor]:
        """Iterate over slices along the leading dimension (axis 0).

        Yields:
            Sub-tensors along axis 0.
        """
        if not self._shape:
            raise_pax_domain_error(
                IndexSpecDomainFault(
                    index_repr="iter()",
                    shape=self._shape,
                    detail="iteration over a 0-d tensor",
                    is_type_error=True,
                )
            )
        for idx in range(self._shape[0]):
            yield self[idx]

    def __repr__(self) -> str:
        """Return a readable string representation of the tensor without materializing data.

        Returns:
            Formatted `Tensor(...)` string.
        """
        return f"Tensor(shape={self._shape}, dtype={self._dtype.value})"

    def __getitem__(self, key: IndexSpec) -> Tensor:
        """Index or slice the tensor via `ml_switcheroo_compiler` indexing and `take` ops.

        Supports integers, slices, step slices, `Ellipsis` (`...`), `None` (new axis),
        and 1D/N-D integer index `Tensor`s or sequences.

        Args:
            key: Single index item or tuple of index items.

        Returns:
            Indexed or sliced `Tensor`.
        """
        items: list[IndexAtom] = list(key) if isinstance(key, tuple) else [key]

        if len(items) == 1 and isinstance(items[0], (Tensor, Sequence)):
            return _gather_axis(self, items[0], axis=0)

        non_none_count = 0
        for it in items:
            if it is not None and it is not Ellipsis:
                non_none_count += 1

        expanded: list[IndexAtom] = []
        for it in items:
            if it is Ellipsis:
                missing = _int_max(0, self.ndim - non_none_count)
                expanded.extend([slice(None)] * missing)
                non_none_count += missing
            else:
                expanded.append(it)

        while sum_non_none(expanded) < self.ndim:
            expanded.append(slice(None))

        cur_tensor: Tensor = self
        basic_key: list[int | SliceAtom | None] = []
        src_axis = 0
        has_sequence_gather = False

        for it in expanded:
            if it is None:
                basic_key.append(None)
            elif isinstance(it, int):
                dim_len = self._shape[src_axis]
                norm_i = it + dim_len if it < 0 else it
                if norm_i < 0 or norm_i >= dim_len:
                    raise_pax_domain_error(
                        IndexSpecDomainFault(
                            index_repr=str(it),
                            shape=self._shape,
                            detail=(
                                f"Index {it} is out of bounds for axis {src_axis} with size {dim_len}"
                            ),
                            is_index_error=True,
                        )
                    )
                basic_key.append(norm_i)
                src_axis += 1
            elif isinstance(it, SliceProtocol):
                basic_key.append(it)
                src_axis += 1
            else:
                has_sequence_gather = True
                src_axis += 1

        if not has_sequence_gather:
            if len(basic_key) == 1:
                sliced_ct = ensure_tensor(cur_tensor._compiler_tensor[basic_key[0]])
            else:
                sliced_ct = ensure_tensor(cur_tensor._compiler_tensor[tuple(basic_key)])
            return Tensor.from_compiler_tensor(sliced_ct, dtype=self._dtype)

        cur_out_axis = 0
        for it in expanded:
            if it is None:
                cur_tensor = _unsqueeze_single_axis(cur_tensor, cur_out_axis)
                cur_out_axis += 1
            elif isinstance(it, int):
                dim_len = cur_tensor.shape[cur_out_axis]
                norm_i = it + dim_len if it < 0 else it
                prefix_slices: tuple[int | SliceAtom, ...] = (
                    (slice(None),) * cur_out_axis
                    + (norm_i,)
                    + (slice(None),) * (cur_tensor.ndim - cur_out_axis - 1)
                )
                step_ct = ensure_tensor(cur_tensor._compiler_tensor[prefix_slices])
                cur_tensor = Tensor.from_compiler_tensor(step_ct, dtype=self._dtype)
            elif isinstance(it, SliceProtocol):
                prefix_slices = (
                    (slice(None),) * cur_out_axis
                    + (it,)
                    + (slice(None),) * (cur_tensor.ndim - cur_out_axis - 1)
                )
                step_ct = ensure_tensor(cur_tensor._compiler_tensor[prefix_slices])
                cur_tensor = Tensor.from_compiler_tensor(step_ct, dtype=self._dtype)
                cur_out_axis += 1
            else:
                seq_or_t: Tensor | Sequence[int] = it if isinstance(it, (Tensor, Sequence)) else ()
                cur_tensor = _gather_axis(cur_tensor, seq_or_t, axis=cur_out_axis)
                cur_out_axis += 1
        return cur_tensor

    def __neg__(self) -> Tensor:
        """Compute elementwise negation `-self` via `ml_switcheroo_compiler.ops.negative` / canonical `Neg`.

        Returns:
            Negated `Tensor`.
        """
        if not _is_traced_call(self._compiler_tensor):
            out_ct = ensure_tensor(_cops.negative(self._compiler_tensor))
        else:
            out_ct = _emit_canonical_node(
                "Neg",
                [self._compiler_tensor],
                {},
                self._shape,
                self._compiler_tensor.dtype,
            )
        return Tensor.from_compiler_tensor(out_ct, dtype=self._dtype)

    def __pos__(self) -> Tensor:
        """Compute elementwise unary positive `+self`.

        Returns:
            Copy of `self`.
        """
        return self.copy()

    def __abs__(self) -> Tensor:
        """Compute elementwise absolute value `abs(self)` via `ml_switcheroo_compiler.ops.abs`.

        Returns:
            Absolute value `Tensor`.
        """
        out_ct = ensure_tensor(_cops.abs(self._compiler_tensor))
        return Tensor.from_compiler_tensor(out_ct, dtype=self._dtype)

    def __add__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise addition `self + other` via compiler `add` / canonical `Add`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Sum `Tensor`.
        """
        return _dispatch_binary_arith("Add", _cops.add, self, other)

    def __radd__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise addition `other + self` via compiler `add` / canonical `Add`.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            Sum `Tensor`.
        """
        return _dispatch_binary_arith("Add", _cops.add, other, self)

    def __sub__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise subtraction `self - other` via compiler `subtract` / canonical `Sub`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Difference `Tensor`.
        """
        return _dispatch_binary_arith("Sub", _cops.subtract, self, other)

    def __rsub__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise subtraction `other - self` via compiler `subtract` / canonical `Sub`.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            Difference `Tensor`.
        """
        return _dispatch_binary_arith("Sub", _cops.subtract, other, self)

    def __mul__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise multiplication `self * other` via compiler `multiply` / canonical `Mul`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Product `Tensor`.
        """
        return _dispatch_binary_arith("Mul", _cops.multiply, self, other)

    def __rmul__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise multiplication `other * self` via compiler `multiply` / canonical `Mul`.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            Product `Tensor`.
        """
        return _dispatch_binary_arith("Mul", _cops.multiply, other, self)

    def __truediv__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise true division `self / other` via compiler `divide` / canonical `Div`.

        Args:
            other: Right-hand tensor or scalar divisor.

        Returns:
            Quotient `Tensor`.
        """
        return _dispatch_binary_arith("Div", _cops.divide, self, other, force_float=True)

    def __rtruediv__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise true division `other / self` via compiler `divide` / canonical `Div`.

        Args:
            other: Left-hand tensor or scalar dividend.

        Returns:
            Quotient `Tensor`.
        """
        return _dispatch_binary_arith("Div", _cops.divide, other, self, force_float=True)

    def __floordiv__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise floor division `self // other` via `ml_switcheroo_compiler.ops.floor_divide`.

        Args:
            other: Right-hand tensor or scalar divisor.

        Returns:
            Floor quotient `Tensor`.
        """
        ct_a, ct_b, _, out_dt = _prepare_binary_operands(self, other)
        return Tensor.from_compiler_tensor(
            ensure_tensor(_cops.floor_divide(ct_a, ct_b)),
            dtype=out_dt,
        )

    def __rfloordiv__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise floor division `other // self` via `ml_switcheroo_compiler.ops.floor_divide`.

        Args:
            other: Left-hand tensor or scalar dividend.

        Returns:
            Floor quotient `Tensor`.
        """
        ct_a, ct_b, _, out_dt = _prepare_binary_operands(other, self)
        return Tensor.from_compiler_tensor(
            ensure_tensor(_cops.floor_divide(ct_a, ct_b)),
            dtype=out_dt,
        )

    def __pow__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise exponentiation `self ** other` via compiler `power` / canonical `Pow`.

        Args:
            other: Right-hand exponent tensor or scalar.

        Returns:
            Exponentiated `Tensor`.
        """
        return _dispatch_binary_arith("Pow", _cops.power, self, other)

    def __rpow__(self, other: TensorOrScalar) -> Tensor:
        """Compute reflected elementwise exponentiation `other ** self` via compiler `power` / canonical `Pow`.

        Args:
            other: Left-hand base tensor or scalar.

        Returns:
            Exponentiated `Tensor`.
        """
        return _dispatch_binary_arith("Pow", _cops.power, other, self)

    def __matmul__(self, other: TensorOrScalar) -> Tensor:
        """Compute matrix multiplication `self @ other` via `zero_pax._tensor_linalg.matmul`.

        Args:
            other: Right-hand tensor operand.

        Returns:
            Matrix product `Tensor`.
        """
        from zero_pax._tensor_linalg import matmul

        return matmul(self, other)

    def __lt__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise less-than comparison `self < other` via compiler `less` / canonical `Less`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.less(ct_a, ct_b)), dtype=DType.bool
            )
        traced_ct = _emit_canonical_node(
            "Less", [ct_a, ct_b], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __le__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise less-or-equal comparison `self <= other` via compiler `less_equal` / canonical `LessEqual`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.less_equal(ct_a, ct_b)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "LessEqual", [ct_a, ct_b], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __gt__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise greater-than comparison `self > other` via compiler `greater` / canonical `Greater`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.greater(ct_a, ct_b)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "Greater",
            [ct_a, ct_b],
            {},
            out_shape,
            CompilerCoreDType.bool,
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __ge__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise greater-or-equal comparison `self >= other` via compiler `greater_equal` / canonical `GreaterEqual`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.greater_equal(ct_a, ct_b)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "GreaterEqual", [ct_a, ct_b], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __eq__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise equality comparison `self == other` via compiler `equal` / canonical `Equal`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.equal(ct_a, ct_b)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "Equal", [ct_a, ct_b], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __ne__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise inequality comparison `self != other` via compiler `not_equal` / canonical `NotEqual`.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ct_a, ct_b, out_shape, _ = _prepare_binary_operands(self, other)
        if not _is_traced_call(ct_a, ct_b):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.not_equal(ct_a, ct_b)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "NotEqual", [ct_a, ct_b], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __or__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise logical OR `self | other` via compiler `logical_or` / canonical `LogicalOr`.

        Args:
            other: Right-hand mask tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ta = asarray(self)
        tb = asarray(other)
        out_shape = _broadcast_shapes(ta.shape, tb.shape)
        ca = ta._compiler_tensor if ta.dtype == DType.bool else (ta != 0.0)._compiler_tensor
        cb = tb._compiler_tensor if tb.dtype == DType.bool else (tb != 0.0)._compiler_tensor
        if not _is_traced_call(ca, cb):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.logical_or(ca, cb)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "LogicalOr", [ca, cb], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)

    def __and__(self, other: TensorOrScalar) -> Tensor:
        """Compute elementwise logical AND `self & other` via compiler `logical_and` / canonical `LogicalAnd`.

        Args:
            other: Right-hand mask tensor or scalar operand.

        Returns:
            Boolean mask `Tensor`.
        """
        ta = asarray(self)
        tb = asarray(other)
        out_shape = _broadcast_shapes(ta.shape, tb.shape)
        ca = ta._compiler_tensor if ta.dtype == DType.bool else (ta != 0.0)._compiler_tensor
        cb = tb._compiler_tensor if tb.dtype == DType.bool else (tb != 0.0)._compiler_tensor
        if not _is_traced_call(ca, cb):
            return Tensor.from_compiler_tensor(
                ensure_tensor(_cops.logical_and(ca, cb)),
                dtype=DType.bool,
            )
        traced_ct = _emit_canonical_node(
            "LogicalAnd", [ca, cb], {}, out_shape, CompilerCoreDType.bool
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=DType.bool)


TensorAtom: TypeAlias = (
    Tensor
    | JaxArray
    | CompilerTensor
    | ProxyTensor
    | Scalar
    | str
    | None
    | DType
    | ToListProtocol
    | FunctionType
    | BuiltinFunctionType
    | MethodType
)
TensorOrScalar: TypeAlias = (
    TensorAtom
    | VariadicCallableProtocol
    | TypedVariadicCallable[TensorAtom]
    | NestedSequence
    | Sequence[TensorAtom]
    | Sequence[Sequence[TensorAtom]]
    | Mapping[str, TensorAtom]
)
IndexAtom: TypeAlias = int | SliceAtom | EllipsisType | None | Tensor | Sequence[int]
IndexSpec: TypeAlias = IndexAtom | tuple[IndexAtom, ...]


def sum_non_none(items: Sequence[IndexAtom]) -> int:
    """Count how many index atoms in `items` are not `None`.

    Args:
        items: Sequence of index specifications.

    Returns:
        Count of non-`None` index items.
    """
    acc = 0
    for it in items:
        if it is not None:
            acc += 1
    return acc


def _unsqueeze_single_axis(tensor: Tensor, axis: int) -> Tensor:
    """Insert a singleton dimension at `axis` via `ml_switcheroo_compiler.ops.expand_dims`.

    Args:
        tensor: Input `Tensor`.
        axis: Non-negative axis position in the expanded tensor.

    Returns:
        Expanded `Tensor`.
    """
    if not _is_traced_call(tensor._compiler_tensor):
        out_ct = ensure_tensor(_cops.expand_dims(tensor._compiler_tensor, axis=axis))
        return Tensor.from_compiler_tensor(out_ct, dtype=tensor.dtype)
    out_shape = tensor.shape[:axis] + (1,) + tensor.shape[axis:]
    out_ct = _emit_canonical_node(
        "Unsqueeze",
        [tensor._compiler_tensor],
        {"axes": [axis]},
        out_shape,
        tensor._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(out_ct, dtype=tensor.dtype)


def _gather_axis(
    source: Tensor,
    indices: Tensor | Sequence[int],
    axis: int,
) -> Tensor:
    """Gather slices along `axis` of `source` via `ml_switcheroo_compiler.ops.shape.indexing.take` / canonical `Gather`.

    Args:
        source: Source `Tensor` to gather from.
        indices: Integer index `Tensor` or sequence of indices.
        axis: Target gather axis.

    Returns:
        Gathered `Tensor`.
    """
    dim_len = source.shape[axis] if axis < source.ndim else 1
    if not isinstance(indices, Tensor):
        norm_seq: list[int] = []
        for raw_idx in indices:
            i_val = int(raw_idx)
            if i_val < 0:
                i_val += dim_len
            if i_val < 0 or i_val >= dim_len:
                raise_pax_domain_error(
                    IndexSpecDomainFault(
                        index_repr=str(i_val),
                        shape=source.shape,
                        detail=f"Index {i_val} out of bounds for axis {axis} with size {dim_len}",
                        is_index_error=True,
                    )
                )
            norm_seq.append(i_val)
        idx_t = asarray(norm_seq, dtype=DType.int32)
    else:
        idx_t = indices if indices.dtype in _INTEGER_DTYPES else indices.astype(DType.int32)
        if not _is_traced_call(source._compiler_tensor, idx_t._compiler_tensor):
            neg_mask = idx_t < 0
            wrapped_idx = idx_t + asarray(dim_len, dtype=idx_t.dtype)
            raw_idx_ct = ensure_tensor(
                EagerEvaluator.evaluate(
                    "Where",
                    neg_mask._compiler_tensor,
                    wrapped_idx._compiler_tensor,
                    idx_t._compiler_tensor,
                )
            )
            idx_ct = _cast_compiler_tensor(raw_idx_ct, DType.int32)
            idx_t = Tensor.from_compiler_tensor(idx_ct, dtype=DType.int32)

    if _is_traced_call(source._compiler_tensor, idx_t._compiler_tensor):
        out_shape = source.shape[:axis] + idx_t.shape + source.shape[axis + 1 :]
        traced_ct = _emit_canonical_node(
            "Gather",
            [source._compiler_tensor, idx_t._compiler_tensor],
            {"axis": axis},
            out_shape,
            source._compiler_tensor.dtype,
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=source.dtype)

    taken_ct = ensure_tensor(
        _compiler_take(source._compiler_tensor, idx_t._compiler_tensor, axis=axis)
    )
    return Tensor.from_compiler_tensor(taken_ct, dtype=source.dtype)


def _normalize_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    """Normalize an integer or sequence of integers into a shape tuple.

    Args:
        shape: Single dimension size or sequence of dimension sizes.

    Returns:
        Tuple of ints.
    """
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(d) for d in shape)


def _sequence_contains_tensor_like(items: Sequence[TensorOrScalar]) -> bool:
    """Return `True` if `items` (or a nested list/tuple inside `items`) contains a tensor, `JaxArray`, or `ProxyTensor`.

    Args:
        items: Candidate Python sequence passed to `asarray`.

    Returns:
        `True` when `items` contains at least one tensor-backed or traced element.
    """
    for item in items:
        if isinstance(item, (Tensor, JaxArray, CompilerTensor, ProxyTensor)):
            return True
        if isinstance(item, (list, tuple)) and _sequence_contains_tensor_like(item):
            return True
    return False


def asarray(x: TensorOrScalar, dtype: DType | str | None = None) -> Tensor:
    """Convert `x` into a compiler-backed `Tensor` with zero copies for `Tensor`, `JaxArray`, `CompilerTensor`, and `ProxyTensor`.

    Args:
        x: Input tensor, `zero_jax` array, compiler tensor, proxy tensor, scalar, sequence, or array-like value.
        dtype: Optional target `DType` or string name.

    Returns:
        `Tensor` representation of `x`.
    """
    resolved = resolve_dtype(dtype)
    if isinstance(x, Tensor):
        if resolved is None or x.dtype == resolved:
            return x
        return x.astype(resolved)
    if isinstance(x, JaxArray):
        converted = Tensor.from_jax(x)
        return (
            converted
            if (resolved is None or converted.dtype == resolved)
            else converted.astype(resolved)
        )
    if isinstance(x, (CompilerTensor, ProxyTensor)):
        converted = Tensor.from_compiler_tensor(x)
        return (
            converted
            if (resolved is None or converted.dtype == resolved)
            else converted.astype(resolved)
        )
    if isinstance(x, (list, tuple)) and len(x) > 0 and _sequence_contains_tensor_like(x):
        elem_tensors = [asarray(item, dtype=resolved) for item in x]
        seq_dt = elem_tensors[0].dtype
        for elem in elem_tensors[1:]:
            seq_dt = _promote_dtypes(seq_dt, elem.dtype)
        if resolved is not None:
            seq_dt = resolved
        unsqueezed = [
            _unsqueeze_single_axis(
                elem if elem.dtype == seq_dt else elem.astype(seq_dt),
                0,
            )
            for elem in elem_tensors
        ]
        cts = [u._compiler_tensor for u in unsqueezed]
        if not _is_traced_call(*cts):
            stacked_ct = ensure_tensor(_cops.concatenate(cts, axis=0))
            return Tensor.from_compiler_tensor(stacked_ct, dtype=seq_dt)
        out_shape = (len(unsqueezed),) + elem_tensors[0].shape
        stacked_ct = _emit_canonical_node(
            "Concatenate",
            cts,
            {"axis": 0},
            out_shape,
            _to_compiler_dtype(seq_dt),
        )
        return Tensor.from_compiler_tensor(stacked_ct, dtype=seq_dt)
    flat, shape = _flatten_nested(x)
    return Tensor(flat, shape, dtype=resolved)


def reshape(x: TensorOrScalar, newshape: Sequence[int]) -> Tensor:
    """Give a new shape to a tensor via `EagerEvaluator` / canonical `Reshape` without copying host buffers.

    Args:
        x: Tensor to be reshaped.
        newshape: Target shape tuple or sequence (may contain at most one `-1`).

    Returns:
        Reshaped `Tensor`.
    """
    t = asarray(x)
    raw_dims = [int(d) for d in newshape]
    neg_idx = -1
    neg_count = 0
    for idx, d in enumerate(raw_dims):
        if d < 0:
            neg_idx = idx
            neg_count += 1
    if neg_count == 1:
        known_prod = 1
        for d in raw_dims:
            if d >= 0:
                known_prod *= _int_max(1, d)
        raw_dims[neg_idx] = t.size // _int_max(1, known_prod)
    target_shape = tuple(raw_dims)
    if _shape_size(target_shape) != t.size:
        raise_pax_domain_error(
            ShapeBroadcastDomainFault(
                lhs_shape=t.shape,
                rhs_shape=target_shape,
                operation="reshape",
                detail=f"Cannot reshape tensor of size {t.size} into shape {target_shape}",
            )
        )
    if not _is_traced_call(t._compiler_tensor):
        res_ct = ensure_tensor(EagerEvaluator.evaluate("Reshape", t._compiler_tensor, target_shape))
        return Tensor.from_compiler_tensor(res_ct, dtype=t.dtype)
    res_ct = _emit_canonical_node(
        "Reshape",
        [t._compiler_tensor],
        {"shape": list(target_shape)},
        target_shape,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(res_ct, dtype=t.dtype)


def transpose(x: TensorOrScalar, axes: Sequence[int] | None = None) -> Tensor:
    """Permute the dimensions of a tensor via `EagerEvaluator` / canonical `Transpose`.

    Args:
        x: Input tensor.
        axes: Optional permutation of `[0, 1, ..., ndim - 1]`.

    Returns:
        Transposed `Tensor`.
    """
    t = asarray(x)
    ndim = t.ndim
    perm = (
        tuple(range(ndim - 1, -1, -1))
        if axes is None
        else tuple(ax + ndim if ax < 0 else ax for ax in axes)
    )
    out_shape = tuple(t.shape[p] for p in perm)
    if not _is_traced_call(t._compiler_tensor):
        res_ct = ensure_tensor(EagerEvaluator.evaluate("Transpose", t._compiler_tensor, axes=perm))
        return Tensor.from_compiler_tensor(res_ct, dtype=t.dtype)
    res_ct = _emit_canonical_node(
        "Transpose",
        [t._compiler_tensor],
        {"perm": list(perm)},
        out_shape,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(res_ct, dtype=t.dtype)
