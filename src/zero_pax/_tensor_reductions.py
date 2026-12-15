"""Reduction, argmin/argmax, and cumulative scan operations routed via ml_switcheroo_compiler.ops."""

from __future__ import annotations

from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _cops
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_ir.types import DType

from zero_pax._tensor_core import (
    Tensor,
    TensorOrScalar,
    _emit_canonical_node,
    _is_traced_call,
    _shape_size,
    _unsqueeze_single_axis,
    asarray,
    reshape,
)


def _resolve_reduction_axes(
    ndim: int,
    axis: int | Sequence[int] | None,
) -> tuple[int, ...] | None:
    """Normalize `axis` into `None` (all axes) or a sorted tuple of non-negative axis indices.

    Args:
        ndim: Rank of the input tensor.
        axis: Optional integer axis or sequence of axes.

    Returns:
        `None` when reducing over all axes, or sorted tuple of unique reduced axes.
    """
    if axis is None:
        return None
    if isinstance(axis, int):
        return (axis + ndim if axis < 0 else axis,)
    return tuple(sorted({ax + ndim if ax < 0 else ax for ax in axis}))


def _axis_arg_from_tuple(red_axes: tuple[int, ...] | None) -> int | tuple[int, ...] | None:
    """Convert normalized reduction axes into the axis argument accepted by `ml_switcheroo_compiler.ops`.

    Args:
        red_axes: `None` or non-empty tuple of normalized axes.

    Returns:
        `None`, single `int`, or `tuple[int, ...]`.
    """
    if red_axes is None:
        return None
    return red_axes[0] if len(red_axes) == 1 else red_axes


def _compute_reduced_shape(
    in_shape: tuple[int, ...],
    red_axes: tuple[int, ...] | None,
    keepdims: bool,
) -> tuple[int, ...]:
    """Compute the exact output shape after reducing `in_shape` over `red_axes`.

    Args:
        in_shape: Input tensor shape tuple.
        red_axes: `None` (all axes) or normalized tuple of reduced axes.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Reduced output shape tuple.
    """
    if red_axes is None:
        return (1,) * len(in_shape) if keepdims else ()
    red_set = set(red_axes)
    out_dims: list[int] = []
    for idx, dim in enumerate(in_shape):
        if idx in red_set:
            if keepdims:
                out_dims.append(1)
        else:
            out_dims.append(dim)
    return tuple(out_dims)


def sum(
    x: TensorOrScalar,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Sum tensor elements over `axis` via `ml_switcheroo_compiler.ops.sum` / canonical `ReduceSum`.

    Args:
        x: Input tensor.
        axis: Axis or axes along which a sum is performed.
        keepdims: Whether to retain reduced dimensions with length 1.

    Returns:
        Summed `Tensor`.
    """
    t = asarray(x)
    red_axes = _resolve_reduction_axes(t.ndim, axis)
    if red_axes is not None and len(red_axes) == 0:
        return reshape(t, t.shape)
    keep_bool = bool(keepdims)
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(
            _cops.sum(t._compiler_tensor, axis=_axis_arg_from_tuple(red_axes), keepdims=keep_bool)
        )
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    attrs: dict[str, OpValue] = {"keepdims": 1 if keep_bool else 0}
    if red_axes is not None:
        attrs["axes"] = list(red_axes)
    out_shape = _compute_reduced_shape(t.shape, red_axes, keep_bool)
    ct = _emit_canonical_node(
        "ReduceSum",
        [t._compiler_tensor],
        attrs,
        out_shape,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def mean(
    x: TensorOrScalar,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute arithmetic mean along `axis` via `ml_switcheroo_compiler.ops.mean` / canonical `ReduceSum / N`.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the means are computed.
        keepdims: Whether to retain reduced dimensions with length 1.

    Returns:
        Mean `Tensor`.
    """
    t = asarray(x)
    red_axes = _resolve_reduction_axes(t.ndim, axis)
    if red_axes is not None and len(red_axes) == 0:
        return reshape(t, t.shape)
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(
            _cops.mean(
                t._compiler_tensor,
                axis=_axis_arg_from_tuple(red_axes),
                keepdims=bool(keepdims),
            )
        )
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    reduced_dims = t.shape if red_axes is None else tuple(t.shape[ax] for ax in red_axes)
    count = float(_shape_size(reduced_dims)) if reduced_dims else 1.0
    return sum(t, axis=axis, keepdims=keepdims) / count


def var(
    x: TensorOrScalar,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Compute population variance along `axis` via differentiable compiler `mean` and `square` ops.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the variance is computed.
        keepdims: Whether to retain reduced dimensions with length 1.

    Returns:
        Variance `Tensor`.
    """
    t = asarray(x)
    mu = mean(t, axis=axis, keepdims=True)
    diff = t - mu
    sq = (
        diff * diff
        if _is_traced_call(diff._compiler_tensor)
        else Tensor.from_compiler_tensor(
            ensure_tensor(_cops.square(diff._compiler_tensor)),
            dtype=t.dtype,
        )
    )
    return mean(sq, axis=axis, keepdims=keepdims)


def max(
    x: TensorOrScalar,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Return maximum along `axis` via `ml_switcheroo_compiler.ops.max` / canonical `ReduceMax`.

    Args:
        x: Input tensor.
        axis: Axis or axes along which to operate.
        keepdims: Whether to retain reduced dimensions with length 1.

    Returns:
        Maximum `Tensor`.
    """
    t = asarray(x)
    red_axes = _resolve_reduction_axes(t.ndim, axis)
    if red_axes is not None and len(red_axes) == 0:
        return reshape(t, t.shape)
    keep_bool = bool(keepdims)
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(
            _cops.max(t._compiler_tensor, axis=_axis_arg_from_tuple(red_axes), keepdims=keep_bool)
        )
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    attrs: dict[str, OpValue] = {"keepdims": 1 if keep_bool else 0}
    if red_axes is not None:
        attrs["axes"] = list(red_axes)
    out_shape = _compute_reduced_shape(t.shape, red_axes, keep_bool)
    ct = _emit_canonical_node(
        "ReduceMax",
        [t._compiler_tensor],
        attrs,
        out_shape,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def min(
    x: TensorOrScalar,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Return minimum along `axis` via `ml_switcheroo_compiler.ops.min` / canonical `ReduceMin`.

    Args:
        x: Input tensor.
        axis: Axis or axes along which to operate.
        keepdims: Whether to retain reduced dimensions with length 1.

    Returns:
        Minimum `Tensor`.
    """
    t = asarray(x)
    red_axes = _resolve_reduction_axes(t.ndim, axis)
    if red_axes is not None and len(red_axes) == 0:
        return reshape(t, t.shape)
    keep_bool = bool(keepdims)
    if not _is_traced_call(t._compiler_tensor):
        ct = ensure_tensor(
            _cops.min(t._compiler_tensor, axis=_axis_arg_from_tuple(red_axes), keepdims=keep_bool)
        )
        return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
    attrs: dict[str, OpValue] = {"keepdims": 1 if keep_bool else 0}
    if red_axes is not None:
        attrs["axes"] = list(red_axes)
    out_shape = _compute_reduced_shape(t.shape, red_axes, keep_bool)
    ct = _emit_canonical_node(
        "ReduceMin",
        [t._compiler_tensor],
        attrs,
        out_shape,
        t._compiler_tensor.dtype,
    )
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)


def argmin(
    x: TensorOrScalar,
    axis: int | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Return indices of minimum values along `axis` via `ml_switcheroo_compiler.ops.argmin`.

    Args:
        x: Input tensor.
        axis: Optional axis along which to find minimum indices.
        keepdims: Whether to retain the reduced axis with size 1.

    Returns:
        Integer index `Tensor`.
    """
    t = asarray(x)
    if axis is None:
        flat_t = reshape(t, (t.size,))
        idx_ct = ensure_tensor(_cops.argmin(flat_t._compiler_tensor, axis=0))
        res_t = Tensor.from_compiler_tensor(idx_ct).astype(DType.int32)
        target_shape = (1,) * t.ndim if keepdims else ()
        return reshape(res_t, target_shape)
    norm_ax = axis + t.ndim if axis < 0 else axis
    idx_ct = ensure_tensor(_cops.argmin(t._compiler_tensor, axis=norm_ax))
    res_t = Tensor.from_compiler_tensor(idx_ct).astype(DType.int32)
    return _unsqueeze_single_axis(res_t, norm_ax) if keepdims else res_t


def argmax(
    x: TensorOrScalar,
    axis: int | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Return indices of maximum values along `axis` via `ml_switcheroo_compiler.ops.argmax`.

    Args:
        x: Input tensor.
        axis: Optional axis along which to find maximum indices.
        keepdims: Whether to retain the reduced axis with size 1.

    Returns:
        Integer index `Tensor`.
    """
    t = asarray(x)
    if axis is None:
        flat_t = reshape(t, (t.size,))
        idx_ct = ensure_tensor(_cops.argmax(flat_t._compiler_tensor, axis=0))
        res_t = Tensor.from_compiler_tensor(idx_ct).astype(DType.int32)
        target_shape = (1,) * t.ndim if keepdims else ()
        return reshape(res_t, target_shape)
    norm_ax = axis + t.ndim if axis < 0 else axis
    idx_ct = ensure_tensor(_cops.argmax(t._compiler_tensor, axis=norm_ax))
    res_t = Tensor.from_compiler_tensor(idx_ct).astype(DType.int32)
    return _unsqueeze_single_axis(res_t, norm_ax) if keepdims else res_t


def cumsum(x: TensorOrScalar, axis: int = 0) -> Tensor:
    """Return cumulative sum along `axis` via `ml_switcheroo_compiler.ops.cumsum`.

    Args:
        x: Input tensor.
        axis: Axis along which the cumulative sum is computed.

    Returns:
        Cumulative sum `Tensor`.
    """
    t = asarray(x)
    norm_ax = axis + t.ndim if axis < 0 else axis
    ct = ensure_tensor(_cops.cumsum(t._compiler_tensor, axis=norm_ax))
    return Tensor.from_compiler_tensor(ct, dtype=t.dtype)
