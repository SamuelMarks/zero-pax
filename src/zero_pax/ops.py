"""Public functional tensor and neural network operations namespace for zero_pax."""

from __future__ import annotations

from collections.abc import Sequence

from zero_pax._tensor_ops import (
    DType,
    Tensor,
    TensorOrScalar,
    abs,
    arange,
    argmax,
    argmin,
    array,
    asarray,
    broadcast_to,
    clip,
    concatenate,
    conv_general_dilated,
    cos,
    cumsum,
    dot,
    einsum,
    erf,
    exp,
    expand_dims,
    eye,
    floor,
    full,
    gather,
    inf,
    log,
    log1p,
    matmul,
    max,
    maximum,
    mean,
    min,
    minimum,
    nan,
    one_hot,
    ones,
    ones_like,
    pad,
    pi,
    reshape,
    resolve_dtype,
    roll,
    rsqrt,
    sin,
    split,
    sqrt,
    square,
    squeeze,
    sum,
    take,
    tanh,
    transpose,
    var,
    where,
    zeros,
    zeros_like,
)


def relu(x: TensorOrScalar) -> Tensor:
    """Apply Rectified Linear Unit (`max(0, x)`) elementwise.

    Args:
        x: Input tensor or scalar.

    Returns:
        ReLU-activated `Tensor`.
    """
    return maximum(0.0, asarray(x))


def sigmoid(x: TensorOrScalar) -> Tensor:
    """Apply logistic sigmoid (`1 / (1 + exp(-x))`) elementwise.

    Args:
        x: Input tensor or scalar.

    Returns:
        Sigmoid-activated `Tensor`.
    """
    t = asarray(x)
    return 1.0 / (1.0 + exp(-t))


def silu(x: TensorOrScalar) -> Tensor:
    """Apply Sigmoid Linear Unit / Swish (`x / (1 + exp(-x))`) elementwise.

    Args:
        x: Input tensor or scalar.

    Returns:
        SiLU-activated `Tensor`.
    """
    t = asarray(x)
    return t / (1.0 + exp(-t))


def swish(x: TensorOrScalar) -> Tensor:
    """Apply Swish (`x * sigmoid(x)`) elementwise.

    Args:
        x: Input tensor or scalar.

    Returns:
        Swish-activated `Tensor`.
    """
    return silu(x)


def gelu(x: TensorOrScalar, approximate: bool = True) -> Tensor:
    """Apply Gaussian Error Linear Unit (tanh-approximate or exact `erf`) elementwise.

    Args:
        x: Input tensor or scalar.
        approximate: Whether to use the tanh approximation (`True`) or exact `erf` (`False`).

    Returns:
        GELU-activated `Tensor`.
    """
    t = asarray(x)
    if approximate:
        cdf = 0.5 * (1.0 + tanh(sqrt(2.0 / pi) * (t + 0.044715 * (t**3))))
        return t * cdf
    return 0.5 * t * (1.0 + erf(t / sqrt(2.0)))


def softmax(x: TensorOrScalar, axis: int = -1) -> Tensor:
    """Compute numerically stable softmax probabilities along `axis`.

    Args:
        x: Input logits tensor.
        axis: Axis along which softmax normalization is performed.

    Returns:
        Probability distribution `Tensor` summing to `1.0` along `axis`.
    """
    t = asarray(x)
    shifted = t - max(t, axis=axis, keepdims=True)
    exp_t = exp(shifted)
    return exp_t / maximum(sum(exp_t, axis=axis, keepdims=True), 1e-12)


def log_softmax(x: TensorOrScalar, axis: int = -1) -> Tensor:
    """Compute numerically stable log-softmax values along `axis`.

    Args:
        x: Input logits tensor.
        axis: Axis along which log-softmax normalization is performed.

    Returns:
        Log-probability `Tensor` normalized along `axis`.
    """
    t = asarray(x)
    shifted = t - max(t, axis=axis, keepdims=True)
    return shifted - log(maximum(sum(exp(shifted), axis=axis, keepdims=True), 1e-12))


def stack(tensors: Sequence[TensorOrScalar], axis: int = 0) -> Tensor:
    """Join a sequence of equal-shaped tensors along a new `axis`.

    Args:
        tensors: Non-empty sequence of tensors to stack.
        axis: Axis index in the result tensor along which inputs are stacked.

    Returns:
        Stacked `Tensor`.
    """
    converted = [asarray(t) for t in tensors]
    out_ndim = converted[0].ndim + 1
    norm_ax = axis + out_ndim if axis < 0 else axis
    expanded = [expand_dims(t, axis=norm_ax) for t in converted]
    return concatenate(expanded, axis=norm_ax)


__all__ = [
    "DType",
    "Tensor",
    "TensorOrScalar",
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
    "einsum",
    "erf",
    "exp",
    "expand_dims",
    "eye",
    "floor",
    "full",
    "gather",
    "gelu",
    "inf",
    "log",
    "log1p",
    "log_softmax",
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
    "relu",
    "reshape",
    "resolve_dtype",
    "roll",
    "rsqrt",
    "sigmoid",
    "silu",
    "sin",
    "softmax",
    "split",
    "sqrt",
    "square",
    "squeeze",
    "stack",
    "sum",
    "swish",
    "take",
    "tanh",
    "transpose",
    "var",
    "where",
    "zeros",
    "zeros_like",
]
