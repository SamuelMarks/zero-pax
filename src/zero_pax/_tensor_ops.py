"""Typed tensor operations for zero_pax routed 100% through ml_switcheroo_compiler.ops."""

from __future__ import annotations

from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _cops
from ml_switcheroo_compiler.core.dtype import DType as CompilerCoreDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops.distributed_ops import broadcast_to as _compiler_broadcast_to
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.ops.nn.activations import one_hot as _compiler_one_hot
from ml_switcheroo_compiler.ops.shape._pad_tile_padding import pad as _compiler_pad
from ml_switcheroo_compiler.ops.shape.indexing import gather as _compiler_gather
from ml_switcheroo_compiler.tracing import ProxyTensor
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_ir.types import DType

from zero_pax._errors import (
    LayerParameterDomainFault,
    ShapeBroadcastDomainFault,
    raise_pax_domain_error,
)
from zero_pax._tensor_core import (
    IndexAtom,
    IndexSpec,
    NestedSequence,
    Scalar,
    SliceAtom,
    Tensor,
    TensorOrScalar,
    ToListProtocol,
    TypedVariadicCallable,
    VariadicCallableProtocol,
    _broadcast_flat,
    _broadcast_shapes,
    _cast_compiler_tensor,
    _compute_strides,
    _emit_canonical_node,
    _gather_axis,
    _int_sum,
    _is_traced_call,
    _normalize_shape,
    _prepare_binary_operands,
    _promote_dtypes,
    _shape_size,
    _to_compiler_dtype,
    _unsqueeze_single_axis,
    _validate_broadcast_target,
    asarray,
    eager_execution_scope,
    get_active_graph,
    get_eager_mode,
    inf,
    is_traced_tensor,
    nan,
    pi,
    register_graph_input,
    reset_active_graph,
    reshape,
    resolve_dtype,
    set_eager_mode,
    transpose,
)
from zero_pax._tensor_linalg import (
    conv_general_dilated,
    dot,
    einsum,
    extract_patches_1d,
    extract_patches_2d,
    matmul,
)
from zero_pax._tensor_reductions import (
    argmax,
    argmin,
    cumsum,
    max,
    mean,
    min,
    sum,
    var,
)


def array(x: TensorOrScalar, dtype: DType | str | None = None) -> Tensor:
    """Create a `Tensor` from `x` with optional `dtype`.

    Args:
        x: Input tensor, scalar, or nested sequence.
        dtype: Optional data type or string name.

    Returns:
        Constructed `Tensor`.
    """
    return asarray(x, dtype=dtype)


def zeros(shape: int | Sequence[int], dtype: DType | str | None = None) -> Tensor:
    """Create a tensor filled with `0.0` via `ml_switcheroo_compiler.ops.zeros`.

    Args:
        shape: Output tensor shape.
        dtype: Optional data type or string name.

    Returns:
        Zero-initialized `Tensor`.
    """
    norm_shape = _normalize_shape(shape)
    ir_dt = resolve_dtype(dtype) or DType.float32
    if not _is_traced_call():
        ct = ensure_tensor(_cops.zeros(shape=norm_shape, dtype=_to_compiler_dtype(ir_dt)))
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    return full(norm_shape, 0.0, dtype=ir_dt)


def zeros_like(x: TensorOrScalar, dtype: DType | str | None = None) -> Tensor:
    """Create a tensor of zeros with the same shape as `x` via `ml_switcheroo_compiler.ops.zeros_like`.

    Args:
        x: Reference tensor or array.
        dtype: Optional override data type or string name.

    Returns:
        Zero-initialized `Tensor` matching `x.shape`.
    """
    t = asarray(x)
    ir_dt = resolve_dtype(dtype) or t.dtype
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(_cops.zeros_like(t._compiler_tensor, dtype=_to_compiler_dtype(ir_dt)))
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    return full(t.shape, 0.0, dtype=ir_dt)


def ones(shape: int | Sequence[int], dtype: DType | str | None = None) -> Tensor:
    """Create a tensor filled with `1.0` via `ml_switcheroo_compiler.ops.ones`.

    Args:
        shape: Output tensor shape.
        dtype: Optional data type or string name.

    Returns:
        One-initialized `Tensor`.
    """
    norm_shape = _normalize_shape(shape)
    ir_dt = resolve_dtype(dtype) or DType.float32
    if not _is_traced_call():
        ct = ensure_tensor(_cops.ones(shape=norm_shape, dtype=_to_compiler_dtype(ir_dt)))
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    return full(norm_shape, 1.0, dtype=ir_dt)


def ones_like(x: TensorOrScalar, dtype: DType | str | None = None) -> Tensor:
    """Create a tensor of ones with the same shape as `x` via `ml_switcheroo_compiler.ops.ones_like`.

    Args:
        x: Reference tensor or array.
        dtype: Optional override data type or string name.

    Returns:
        One-initialized `Tensor` matching `x.shape`.
    """
    t = asarray(x)
    ir_dt = resolve_dtype(dtype) or t.dtype
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(_cops.ones_like(t._compiler_tensor, dtype=_to_compiler_dtype(ir_dt)))
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    return full(t.shape, 1.0, dtype=ir_dt)


def full(
    shape: int | Sequence[int],
    fill_value: float | int | Tensor,
    dtype: DType | str | None = None,
) -> Tensor:
    """Create a tensor of `shape` filled with `fill_value` via compiler `full` / canonical `ConstantOfShape`.

    Args:
        shape: Output tensor shape.
        fill_value: Scalar constant to fill the tensor with.
        dtype: Optional data type or string name.

    Returns:
        Constant-filled `Tensor`.
    """
    norm_shape = _normalize_shape(shape)
    ir_dt = resolve_dtype(dtype) or DType.float32
    comp_dt = _to_compiler_dtype(ir_dt)
    if not _is_traced_call():
        ct = ensure_tensor(
            _cops.full(
                shape=norm_shape,
                fill_value=float(fill_value),
                dtype=comp_dt,
            )
        )
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    scalar_val: float | int | bool
    if comp_dt == CompilerCoreDType.bool:
        scalar_val = bool(float(fill_value) != 0.0)
    elif "float" in comp_dt.value:
        scalar_val = float(fill_value)
    else:
        scalar_val = int(float(fill_value))
    shape_vec = list(norm_shape)
    shape_id = TracingNodeBuilder.create_constant_node(shape_vec, (len(shape_vec),))
    shape_proxy = CompilerTensor(
        data=ProxyTensor(id=shape_id, shape=(len(shape_vec),), dtype="int64"),
        config=CompilerTensorConfig(shape=(len(shape_vec),), dtype=CompilerCoreDType.int64),
    )
    ct = _emit_canonical_node(
        "ConstantOfShape",
        [shape_proxy],
        {"value": scalar_val},
        norm_shape,
        comp_dt,
    )
    return Tensor.from_compiler_tensor(ct, dtype=ir_dt)


def arange(
    start: float,
    stop: float | None = None,
    step: float = 1.0,
    dtype: DType | str | None = None,
) -> Tensor:
    """Return evenly spaced values within `[start, stop)` via `ml_switcheroo_compiler.ops.arange`.

    Args:
        start: Start of interval (or `stop` when `stop` is `None`).
        stop: End of interval (exclusive).
        step: Spacing between values.
        dtype: Optional data type or string name.

    Returns:
        1D `Tensor` of evenly spaced values.
    """
    ir_dt = resolve_dtype(dtype) or DType.float32
    comp_dt = _to_compiler_dtype(ir_dt)
    if step == 0.0:
        return zeros((0,), dtype=ir_dt)
    actual_start = 0.0 if stop is None else float(start)
    actual_stop = float(start) if stop is None else float(stop)
    if not _is_traced_call():
        ct = ensure_tensor(
            _cops.arange(
                start=actual_start,
                stop=actual_stop,
                step=float(step),
                dtype=comp_dt,
            )
        )
        return Tensor.from_compiler_tensor(ct, dtype=ir_dt)
    vals_f: list[float] = []
    cur = actual_start
    delta = float(step)
    if delta > 0.0:
        while cur < actual_stop - 1e-12:
            vals_f.append(cur)
            cur += delta
    else:
        while cur > actual_stop + 1e-12:
            vals_f.append(cur)
            cur += delta
    payload: list[float] | list[int] = (
        vals_f if "float" in comp_dt.value else [int(v) for v in vals_f]
    )
    out_shape = (len(payload),)
    out_id = TracingNodeBuilder.create_constant_node(payload, out_shape)
    proxy = ProxyTensor(id=out_id, shape=out_shape, dtype=comp_dt.value)
    return Tensor.from_compiler_tensor(proxy, dtype=ir_dt)


def eye(
    n: int,
    m: int | None = None,
    dtype: DType | str | None = None,
) -> Tensor:
    """Return a 2D diagonal identity tensor via `ml_switcheroo_compiler.ops.eye`.

    Args:
        n: Number of rows in the output.
        m: Number of columns in the output (defaults to `n`).
        dtype: Optional data type or string name.

    Returns:
        Identity/diagonal 2D `Tensor` of shape `(n, m)`.
    """
    ir_dt = resolve_dtype(dtype) or DType.float32
    cols = n if m is None else m
    ct = ensure_tensor(_cops.eye(n, cols, dtype=_to_compiler_dtype(ir_dt)))
    return Tensor.from_compiler_tensor(ct, dtype=ir_dt)


def broadcast_to(x: TensorOrScalar, shape: Sequence[int]) -> Tensor:
    """Broadcast a tensor to `shape` via `ml_switcheroo_compiler.ops.distributed_ops.broadcast_to`.

    Args:
        x: Input tensor or scalar.
        shape: Target shape sequence.

    Returns:
        Broadcasted `Tensor`.
    """
    t = asarray(x)
    target = tuple(int(d) for d in shape)
    _validate_broadcast_target(t.shape, target)
    if _shape_size(target) == 0:
        return zeros(target, dtype=t.dtype)
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(_compiler_broadcast_to(t._compiler_tensor, target))
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    ct = _emit_canonical_node(
        "BroadcastTo",
        [t._compiler_tensor],
        {"shape": list(target)},
        target,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def expand_dims(x: TensorOrScalar, axis: int) -> Tensor:
    """Expand the shape of a tensor by inserting a unit axis via `ml_switcheroo_compiler.ops.expand_dims`.

    Args:
        x: Input tensor.
        axis: Position in the expanded axes where the new axis is placed.

    Returns:
        `Tensor` with an additional unit dimension.
    """
    t = asarray(x)
    new_ndim = t.ndim + 1
    norm_ax = axis + new_ndim if axis < 0 else axis
    return _unsqueeze_single_axis(t, norm_ax)


def squeeze(x: TensorOrScalar, axis: int | Sequence[int] | None = None) -> Tensor:
    """Remove singleton dimensions from `x` via `EagerEvaluator` / canonical `Squeeze`.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to squeeze (`None` squeezes all size-1 axes).

    Returns:
        Squeezed `Tensor`.
    """
    t = asarray(x)
    if axis is None:
        norm_axes: list[int] = []
        for idx, dim in enumerate(t.shape):
            if dim == 1:
                norm_axes.append(idx)
    elif isinstance(axis, int):
        norm_axes = [axis + t.ndim if axis < 0 else axis]
    else:
        norm_axes = sorted(int(a) + t.ndim if int(a) < 0 else int(a) for a in axis)
    if not norm_axes:
        return reshape(t, t.shape)
    if not _is_traced_call(t._compiler_tensor):
        ax_arg: int | tuple[int, ...] = norm_axes[0] if len(norm_axes) == 1 else tuple(norm_axes)
        ct = ensure_tensor(EagerEvaluator.evaluate("Squeeze", t._compiler_tensor, axis=ax_arg))
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    drop = set(norm_axes)
    out_dims: list[int] = []
    for idx, dim in enumerate(t.shape):
        if idx not in drop:
            out_dims.append(dim)
    ct = _emit_canonical_node(
        "Squeeze",
        [t._compiler_tensor],
        {"axes": norm_axes},
        tuple(out_dims),
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def concatenate(tensors: Sequence[TensorOrScalar], axis: int = 0) -> Tensor:
    """Join a sequence of tensors along an existing axis via compiler `concatenate` / canonical `Concatenate`.

    Args:
        tensors: Non-empty sequence of tensors with matching shapes except along `axis`.
        axis: Axis along which the tensors will be joined.

    Returns:
        Concatenated `Tensor`.
    """
    converted = [asarray(t) for t in tensors]
    first = converted[0]
    norm_ax = axis + first.ndim if axis < 0 else axis
    cts = [t._compiler_tensor for t in converted]
    if not _is_traced_call(*cts):
        ct = ensure_tensor(_cops.concatenate(cts, axis=norm_ax))
        return Tensor.from_compiler_tensor(ct, dtype=first.dtype)
    out_axis_dim = _int_sum(t.shape[norm_ax] for t in converted)
    out_shape = first.shape[:norm_ax] + (out_axis_dim,) + first.shape[norm_ax + 1 :]
    ct = _emit_canonical_node(
        "Concatenate",
        cts,
        {"axis": norm_ax},
        out_shape,
        first._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=first.dtype)


def split(
    x: TensorOrScalar,
    indices_or_sections: int | Sequence[int],
    axis: int = 0,
) -> list[Tensor]:
    """Split a tensor along `axis` via `ml_switcheroo_compiler.ops.split` (unpacking multi-output tuples).

    Args:
        x: Tensor to be divided into sub-tensors.
        indices_or_sections: Number of equal sections (`int`) or split index sequence.
        axis: Axis along which to split `x`.

    Returns:
        List of split `Tensor` objects.
    """
    t = asarray(x)
    norm_ax = axis + t.ndim if axis < 0 else axis
    axis_len = t.shape[norm_ax]

    if isinstance(indices_or_sections, int):
        if axis_len % indices_or_sections != 0:
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=t.shape,
                    rhs_shape=(indices_or_sections,),
                    operation="split",
                    detail=(
                        f"array split does not result in an equal division: {axis_len} % {indices_or_sections}"
                    ),
                )
            )
        split_arg: int | list[int] = indices_or_sections
    else:
        split_arg = [int(idx) for idx in indices_or_sections]

    raw_parts = _cops.split(t._compiler_tensor, split_arg, axis=norm_ax)
    return [Tensor.from_compiler_tensor(ensure_tensor(part), dtype=t.dtype) for part in raw_parts]


def pad(
    x: TensorOrScalar,
    pad_width: Sequence[tuple[int, int]],
    mode: str = "constant",
    constant_values: float = 0.0,
) -> Tensor:
    """Pad a tensor via `ml_switcheroo_compiler.ops.shape._pad_tile_padding.pad`.

    Args:
        x: Input tensor to pad.
        pad_width: Sequence of `(before_i, after_i)` padding pairs for each axis.
        mode: Padding mode (`'constant'` or `'edge'`).
        constant_values: Fill value used for `'constant'` padding.

    Returns:
        Padded `Tensor`.
    """
    norm_mode = mode.strip().lower()
    if norm_mode not in ("constant", "edge"):
        raise_pax_domain_error(
            LayerParameterDomainFault(
                layer_name="pad",
                param_name="mode",
                constraint=f"Unsupported pad mode {mode!r}; expected 'constant' or 'edge'.",
            )
        )
    t = asarray(x)
    pads = [(int(b), int(a)) for b, a in pad_width]
    if norm_mode == "constant":
        ct = ensure_tensor(
            _compiler_pad(
                t._compiler_tensor,
                pads,
                mode="constant",
                constant_values=float(constant_values),
            )
        )
    else:
        ct = ensure_tensor(_compiler_pad(t._compiler_tensor, pads, mode="edge"))
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def roll(x: TensorOrScalar, shift: int, axis: int = -1) -> Tensor:
    """Roll tensor elements cyclically along `axis` via `ml_switcheroo_compiler.ops.roll`.

    Args:
        x: Input tensor.
        shift: Number of places by which elements are shifted.
        axis: Axis along which elements are shifted.

    Returns:
        Rolled `Tensor`.
    """
    t = asarray(x)
    norm_ax = axis + t.ndim if axis < 0 else axis
    ct = ensure_tensor(_cops.roll(t._compiler_tensor, shift=int(shift), axis=norm_ax))
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def where(condition: TensorOrScalar, x: TensorOrScalar, y: TensorOrScalar) -> Tensor:
    """Select elements from `x` or `y` depending on `condition` via canonical `Where`.

    Args:
        condition: Boolean or numeric mask tensor (`!= 0` selects `x`, `0` selects `y`).
        x: Values selected where `condition` is truthy.
        y: Values selected where `condition` is falsy.

    Returns:
        Selected `Tensor`.
    """
    tc = asarray(condition)
    if (
        isinstance(y, Tensor)
        and y.dtype in (DType.int8, DType.int16, DType.int32, DType.int64)
        and isinstance(x, int)
        and not isinstance(x, bool)
    ):
        ty = asarray(y)
        tx = asarray(x, dtype=ty.dtype)
    elif (
        isinstance(x, Tensor)
        and x.dtype in (DType.int8, DType.int16, DType.int32, DType.int64)
        and isinstance(y, int)
        and not isinstance(y, bool)
    ):
        tx = asarray(x)
        ty = asarray(y, dtype=tx.dtype)
    else:
        tx = asarray(x)
        ty = asarray(y)
    shape_cx = _broadcast_shapes(tc.shape, tx.shape)
    target_shape = _broadcast_shapes(shape_cx, ty.shape)
    out_dt = _promote_dtypes(tx.dtype, ty.dtype)
    cond_bool = tc if tc.dtype == DType.bool else (tc != 0.0)
    ct_x = _cast_compiler_tensor(tx._compiler_tensor, out_dt)
    ct_y = _cast_compiler_tensor(ty._compiler_tensor, out_dt)
    if not _is_traced_call(cond_bool._compiler_tensor, ct_x, ct_y):
        ct = ensure_tensor(EagerEvaluator.evaluate("Where", cond_bool._compiler_tensor, ct_x, ct_y))
    else:
        ct = _emit_canonical_node(
            "Where",
            [cond_bool._compiler_tensor, ct_x, ct_y],
            {},
            target_shape,
            _to_compiler_dtype(out_dt),
        )
    return Tensor.from_compiler_tensor(ct, dtype=out_dt)


def take(x: TensorOrScalar, indices: TensorOrScalar, axis: int = 0) -> Tensor:
    """Take slices from `x` along `axis` via `ml_switcheroo_compiler.ops.shape.indexing.take`.

    Args:
        x: Source tensor.
        indices: Integer index tensor or sequence.
        axis: Axis along which to gather elements.

    Returns:
        Gathered `Tensor`.
    """
    t = asarray(x)
    norm_ax = axis + t.ndim if axis < 0 else axis
    idx_t = asarray(indices, dtype=DType.int32)
    return _gather_axis(t, idx_t, axis=norm_ax)


def gather(x: TensorOrScalar, indices: TensorOrScalar, axis: int = 0) -> Tensor:
    """Gather elements from `x` along `axis` via `ml_switcheroo_compiler.ops.shape.indexing.gather` / canonical `Gather`.

    Args:
        x: Source tensor.
        indices: Integer index tensor.
        axis: Axis along which to gather.

    Returns:
        Gathered `Tensor`.
    """
    t = asarray(x)
    norm_ax = axis + t.ndim if axis < 0 else axis
    idx_t = asarray(indices, dtype=DType.int32)
    if _is_traced_call(t._compiler_tensor, idx_t._compiler_tensor):
        traced_ct = _emit_canonical_node(
            "GatherElements",
            [t._compiler_tensor, idx_t._compiler_tensor],
            {"axis": norm_ax},
            idx_t.shape,
            t._compiler_tensor.dtype,
        )
        return Tensor.from_compiler_tensor(traced_ct, dtype=t.dtype)
    ct = ensure_tensor(_compiler_gather(t._compiler_tensor, norm_ax, idx_t._compiler_tensor))
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def one_hot(
    indices: TensorOrScalar,
    num_classes: int,
    dtype: DType | str | None = DType.float32,
) -> Tensor:
    """Encode integer `indices` into one-hot vectors of width `num_classes` via compiler `one_hot` / canonical `Equal+Where`.

    Args:
        indices: Integer index tensor.
        num_classes: Depth of the one-hot dimension.
        dtype: Output data type (defaults to `DType.float32`).

    Returns:
        One-hot `Tensor` of shape `(*indices.shape, num_classes)`.
    """
    idx_t = asarray(indices, dtype=DType.int32)
    ir_dt = resolve_dtype(dtype) or DType.float32
    if not _is_traced_call(idx_t._compiler_tensor):
        ct = ensure_tensor(_compiler_one_hot(idx_t._compiler_tensor, int(num_classes)))
        return Tensor.from_compiler_tensor(ct).astype(ir_dt)
    expanded = expand_dims(idx_t, axis=idx_t.ndim)
    classes = arange(0, int(num_classes), 1, dtype=DType.int32)
    return where(
        expanded == classes,
        full((), 1.0, dtype=ir_dt),
        full((), 0.0, dtype=ir_dt),
    )


def abs(x: TensorOrScalar) -> Tensor:
    """Compute elementwise absolute value via `ml_switcheroo_compiler.ops.abs`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Absolute value `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.abs(t._compiler_tensor)), dtype=t.dtype)


def exp(x: TensorOrScalar) -> Tensor:
    """Compute elementwise exponential via `ml_switcheroo_compiler.ops.exp`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Exponential `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.exp(t._compiler_tensor)), dtype=t.dtype)


def log(x: TensorOrScalar) -> Tensor:
    """Compute elementwise natural logarithm via `ml_switcheroo_compiler.ops.log`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Natural logarithm `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.log(t._compiler_tensor)), dtype=t.dtype)


def log1p(x: TensorOrScalar) -> Tensor:
    """Compute elementwise `log(1 + x)` via `ml_switcheroo_compiler.ops.log1p`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Elementwise `log(1 + x)` `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(
        ensure_tensor(_cops.log1p(t._compiler_tensor)),
        dtype=t.dtype,
    )


def sqrt(x: TensorOrScalar) -> Tensor:
    """Compute elementwise square root via `ml_switcheroo_compiler.ops.sqrt`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Square root `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.sqrt(t._compiler_tensor)), dtype=t.dtype)


def rsqrt(x: TensorOrScalar) -> Tensor:
    """Compute elementwise reciprocal square root `1 / sqrt(x)` via `ml_switcheroo_compiler.ops.rsqrt`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Reciprocal square root `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(
        ensure_tensor(_cops.rsqrt(t._compiler_tensor)),
        dtype=t.dtype,
    )


def square(x: TensorOrScalar) -> Tensor:
    """Compute elementwise square `x * x` via `ml_switcheroo_compiler.ops.square`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Squared `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(
        ensure_tensor(_cops.square(t._compiler_tensor)),
        dtype=t.dtype,
    )


def sin(x: TensorOrScalar) -> Tensor:
    """Compute elementwise trigonometric sine via `ml_switcheroo_compiler.ops.sin`.

    Args:
        x: Input tensor in radians.

    Returns:
        Sine `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.sin(t._compiler_tensor)), dtype=t.dtype)


def cos(x: TensorOrScalar) -> Tensor:
    """Compute elementwise trigonometric cosine via `ml_switcheroo_compiler.ops.cos`.

    Args:
        x: Input tensor in radians.

    Returns:
        Cosine `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.cos(t._compiler_tensor)), dtype=t.dtype)


def tanh(x: TensorOrScalar) -> Tensor:
    """Compute elementwise hyperbolic tangent via `ml_switcheroo_compiler.ops.tanh`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Hyperbolic tangent `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.tanh(t._compiler_tensor)), dtype=t.dtype)


def erf(x: TensorOrScalar) -> Tensor:
    """Compute elementwise Gauss error function via `ml_switcheroo_compiler.ops.erf`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Error function `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(ensure_tensor(_cops.erf(t._compiler_tensor)), dtype=t.dtype)


def floor(x: TensorOrScalar) -> Tensor:
    """Return elementwise floor via `ml_switcheroo_compiler.ops.floor`.

    Args:
        x: Input tensor or scalar.

    Returns:
        Floored `Tensor`.
    """
    t = asarray(x)
    return Tensor.from_compiler_tensor(
        ensure_tensor(_cops.floor(t._compiler_tensor)),
        dtype=t.dtype,
    )


def maximum(x: TensorOrScalar, y: TensorOrScalar) -> Tensor:
    """Compute elementwise maximum of two tensors via compiler `maximum` / canonical `Where(Greater)`.

    Args:
        x: First input tensor or scalar.
        y: Second input tensor or scalar.

    Returns:
        Elementwise maximum `Tensor`.
    """
    ct_a, ct_b, _, out_dt = _prepare_binary_operands(x, y)
    if not _is_traced_call(ct_a, ct_b):
        return Tensor.from_compiler_tensor(ensure_tensor(_cops.maximum(ct_a, ct_b)), dtype=out_dt)
    ta = Tensor.from_compiler_tensor(ct_a, dtype=out_dt)
    tb = Tensor.from_compiler_tensor(ct_b, dtype=out_dt)
    return where(ta > tb, ta, tb)


def minimum(x: TensorOrScalar, y: TensorOrScalar) -> Tensor:
    """Compute elementwise minimum of two tensors via compiler `minimum` / canonical `Where(Less)`.

    Args:
        x: First input tensor or scalar.
        y: Second input tensor or scalar.

    Returns:
        Elementwise minimum `Tensor`.
    """
    ct_a, ct_b, _, out_dt = _prepare_binary_operands(x, y)
    if not _is_traced_call(ct_a, ct_b):
        return Tensor.from_compiler_tensor(ensure_tensor(_cops.minimum(ct_a, ct_b)), dtype=out_dt)
    ta = Tensor.from_compiler_tensor(ct_a, dtype=out_dt)
    tb = Tensor.from_compiler_tensor(ct_b, dtype=out_dt)
    return where(ta < tb, ta, tb)


def clip(
    x: TensorOrScalar,
    a_min: float | TensorOrScalar,
    a_max: float | TensorOrScalar,
) -> Tensor:
    """Clip (limit) the values in a tensor to `[a_min, a_max]` via compiler `maximum` and `minimum`.

    Args:
        x: Input tensor to clip.
        a_min: Minimum threshold value.
        a_max: Maximum threshold value.

    Returns:
        Clipped `Tensor`.
    """
    return minimum(maximum(x, a_min), a_max)


__all__ = [
    "DType",
    "IndexAtom",
    "IndexSpec",
    "NestedSequence",
    "Scalar",
    "SliceAtom",
    "Tensor",
    "TensorOrScalar",
    "ToListProtocol",
    "TypedVariadicCallable",
    "VariadicCallableProtocol",
    "_broadcast_flat",
    "_broadcast_shapes",
    "_compute_strides",
    "abs",
    "arange",
    "argmax",
    "argmin",
    "array",
    "asarray",
    "broadcast_to",
    "clip",
    "concatenate",
    "conv_general_dilated",
    "cos",
    "cumsum",
    "dot",
    "eager_execution_scope",
    "einsum",
    "erf",
    "exp",
    "expand_dims",
    "extract_patches_1d",
    "extract_patches_2d",
    "eye",
    "floor",
    "full",
    "gather",
    "get_active_graph",
    "get_eager_mode",
    "inf",
    "is_traced_tensor",
    "log",
    "log1p",
    "matmul",
    "max",
    "maximum",
    "mean",
    "min",
    "minimum",
    "nan",
    "one_hot",
    "ones",
    "ones_like",
    "pad",
    "pi",
    "register_graph_input",
    "reset_active_graph",
    "reshape",
    "resolve_dtype",
    "roll",
    "rsqrt",
    "set_eager_mode",
    "sin",
    "split",
    "sqrt",
    "square",
    "squeeze",
    "sum",
    "take",
    "tanh",
    "transpose",
    "var",
    "where",
    "zeros",
    "zeros_like",
]
