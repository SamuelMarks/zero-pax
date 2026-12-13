"""PyTree parameter extraction, zero-chex validation, and differentiable zero-jax bridges for Praxis."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import zero_chex
import zero_jax
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from zero_jax import numpy as jnp
from zero_jax import random as jax_random
from zero_jax._types import ArrayProtocol as JaxArrayProtocol
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy import ndarray as JaxArray

from zero_pax import _tensor_ops as _ops
from zero_pax._errors import LayerParameterDomainFault, raise_pax_domain_error
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.layers.activations import (
    ELU,
    GELU,
    CubedReLU,
    Identity,
    LeakyReLU,
    ReLU,
    ReLU6,
    Sigmoid,
    SiLU,
    SquaredReLU,
    Swish,
    Tanh,
)
from zero_pax.praxis.layers.embeddings import Embedding
from zero_pax.praxis.layers.linear_pooling import Bias, FeedForward, Linear, MLPBlock
from zero_pax.praxis.layers.normalizations import IdentityNorm, LayerNorm, RmsNorm, RmsNormNoScale
from zero_pax.praxis.layers.quantization_utils import Sequential
from zero_pax.types import BaseParameter, Tensor, WeightInit


def extract_jax_params(
    layer: BasePraxisLayer,
    sample_inputs: Tensor | JaxArray | None = None,
    prng_key: JaxArray | None = None,
) -> dict[str, JaxArray]:
    """Initialize `layer` (optionally running a warmup forward pass) and extract `dict[str, JaxArray]`.

    When `prng_key` is provided, re-initializes each discovered parameter tensor deterministically
    using `zero_jax.random.fold_in(prng_key, idx)` and `layer.params_init` (falling back to
    Glorot/Xavier initialization when `layer.params_init` uses zeros on projection weights).

    Args:
        layer: Praxis layer instance whose parameter tree should be extracted.
        sample_inputs: Optional sample input tensor or `JaxArray` used to trigger lazy `get_variable` creation.
        prng_key: Optional `zero_jax` PRNG key array of shape `(2,)` for deterministic seeding.

    Returns:
        Dictionary mapping hierarchical parameter names (`'linear/w'`, `'bias/b'`) to `JaxArray` leaves.
    """
    if sample_inputs is not None:
        _ = layer(sample_inputs)
    else:
        layer.setup()

    collected = _collect_scoped_tensors(layer, prefix="")
    if prng_key is not None:
        zero_chex.assert_shape(prng_key, (2,))
        base_init = (
            layer.params_init if layer.params_init is not None else WeightInit(method="xavier")
        )
        effective_init = (
            WeightInit(method="xavier", scale=base_init.scale, seed=base_init.seed)
            if base_init.method.lower() == "zeros"
            else base_init
        )
        reseeded: dict[str, Tensor] = {}
        for idx, (name, tensor) in enumerate(sorted(collected.items())):
            key_arr = ensure_jax_array(jax_random.fold_in(prng_key, idx + 1))
            is_bias = name.endswith("/b") or name == "b" or name.endswith("bias")
            if is_bias:
                reseeded[name] = _ops.zeros(tensor.shape, dtype=tensor.dtype)
            else:
                reseeded[name] = effective_init.init_tensor(
                    tensor.shape,
                    dtype=tensor.dtype,
                    prng_key=key_arr,
                )
        bind_jax_params(layer, reseeded)
        collected = reseeded

    return {name: tensor.to_jax() for name, tensor in collected.items()}


def _collect_scoped_tensors(layer: BasePraxisLayer, prefix: str) -> dict[str, Tensor]:
    """Recursively collect leaf `Tensor` parameters from `layer` without duplicate parent aliases.

    Args:
        layer: Praxis layer to traverse.
        prefix: Active slash-delimited scope prefix.

    Returns:
        Flat dictionary mapping canonical scoped parameter names to `Tensor` values.
    """
    layer.setup()
    child_scoped: dict[str, Tensor] = {}
    child_prefixes: list[str] = []
    for sub_name, sub_layer in layer.sublayers.items():
        if isinstance(sub_layer, BasePraxisLayer):
            child_pfx = f"{sub_name}/"
            child_prefixes.append(child_pfx)
            sub_items = _collect_scoped_tensors(sub_layer, prefix=f"{prefix}{child_pfx}")
            child_scoped.update(sub_items)

    own_scoped: dict[str, Tensor] = {}
    for name, param in layer.params.items():
        if any(name.startswith(cp) for cp in child_prefixes):
            continue
        own_scoped[f"{prefix}{name}"] = _ops.asarray(param())

    merged = dict(own_scoped)
    merged.update(child_scoped)
    return merged


def extract_regularization_mask(
    layer: BasePraxisLayer,
    params: Mapping[str, JaxArray | Tensor] | None = None,
    *,
    exclude_1d_biases: bool = True,
) -> dict[str, bool]:
    """Build a boolean weight-decay mask dictionary honoring `BasePraxisLayer.skip_lp_regularization`.

    Args:
        layer: Root `BasePraxisLayer` hierarchy to inspect.
        params: Optional explicit parameter mapping (extracted from `layer` when `None`).
        exclude_1d_biases: Whether 1D bias/scale parameters (`ndim <= 1`) default to `False`.

    Returns:
        Dictionary with identical keys to `params` mapping each parameter to `True` (apply L2
        weight decay) or `False` (skip regularization).
    """
    target_params: Mapping[str, JaxArray | Tensor] = (
        params if params is not None else _collect_scoped_tensors(layer, prefix="")
    )
    skip_scopes = _collect_skip_lp_scopes(layer, prefix="", parent_skip=False)
    mask: dict[str, bool] = {}
    for key, val in target_params.items():
        shape = val.shape
        skipped = skip_scopes.get(key, False)
        if skipped or (exclude_1d_biases and len(shape) <= 1):
            mask[key] = False
        else:
            mask[key] = True
    return mask


def _collect_skip_lp_scopes(
    layer: BasePraxisLayer,
    prefix: str,
    parent_skip: bool,
) -> dict[str, bool]:
    """Collect per-parameter `skip_lp_regularization` flags across `layer` and its sublayers.

    Args:
        layer: Praxis layer node to inspect.
        prefix: Active slash-delimited scope prefix.
        parent_skip: Whether an ancestor layer explicitly enabled `skip_lp_regularization`.

    Returns:
        Mapping from scoped parameter names to effective `skip_lp_regularization` booleans.
    """
    own_skip = bool(layer.skip_lp_regularization) or parent_skip
    flags: dict[str, bool] = {}
    for name in layer.params:
        flags[f"{prefix}{name}"] = own_skip
    for sub_name, sub_layer in layer.sublayers.items():
        if isinstance(sub_layer, BasePraxisLayer):
            flags.update(
                _collect_skip_lp_scopes(
                    sub_layer,
                    prefix=f"{prefix}{sub_name}/",
                    parent_skip=own_skip,
                )
            )
    return flags


def bind_jax_params(
    layer: BasePraxisLayer,
    params: Mapping[str, JaxArray | Tensor],
) -> None:
    """Bind a flat scoped parameter dictionary into `layer` and its nested `sublayers`.

    Args:
        layer: Target `BasePraxisLayer` whose `params` (and child `params`) will be updated.
        params: Mapping of scoped parameter names to `JaxArray` or `Tensor` values.
    """
    for scoped_key, value in params.items():
        pax_t = Tensor.from_jax(value) if isinstance(value, JaxArray) else _ops.asarray(value)
        layer.params[scoped_key] = BaseParameter(pax_t)
        if "/" in scoped_key:
            parts = scoped_key.split("/")
            curr: BasePraxisLayer = layer
            for idx, part in enumerate(parts[:-1]):
                sub = curr.sublayers.get(part)
                if isinstance(sub, BasePraxisLayer):
                    rem_key = "/".join(parts[idx + 1 :])
                    sub.params[rem_key] = BaseParameter(pax_t)
                    curr = sub
                else:
                    break


def validate_param_tree(
    params: Mapping[str, JaxArray | Tensor],
    reference: Mapping[str, JaxArray | Tensor] | None = None,
) -> dict[str, JaxArray]:
    """Validate finiteness (and optional structural/shape/dtype parity) of `params` via `zero_chex`.

    Args:
        params: Candidate parameter mapping to validate.
        reference: Optional reference parameter mapping for shape and dtype equivalence checks.

    Returns:
        Normalized `dict[str, JaxArray]` parameter tree after passing all `zero_chex` assertions.
    """
    jax_tree: dict[str, JaxArray] = {
        k: (v if isinstance(v, JaxArray) else v.to_jax()) for k, v in params.items()
    }
    zero_chex.assert_tree_all_finite(jax_tree)
    if reference is not None:
        ref_tree: dict[str, JaxArray] = {
            k: (v if isinstance(v, JaxArray) else v.to_jax()) for k, v in reference.items()
        }
        zero_chex.assert_trees_all_equal_shapes_and_dtypes(jax_tree, ref_tree)
    return jax_tree


def assert_layer_tensor_rank(tensor: Tensor | JaxArray, expected_rank: int) -> None:
    """Assert that `tensor` has rank `expected_rank` using `zero_chex.assert_rank`.

    Args:
        tensor: `zero_pax.Tensor` or `zero_jax.numpy.ndarray` to verify.
        expected_rank: Expected non-negative integer tensor rank.
    """
    arr = tensor if isinstance(tensor, JaxArray) else tensor.to_jax()
    zero_chex.assert_rank(arr, expected_rank)


def _lookup_scoped_param(
    params: Mapping[str, JaxArray],
    prefix: str,
    local_name: str,
) -> JaxArray:
    """Look up `f'{prefix}{local_name}'` in `params`, raising `ZeroPaxKeyError` if absent.

    Args:
        params: Scoped `JaxArray` parameter dictionary.
        prefix: Active sublayer scope prefix (e.g. `'ffn/linear/'` or `''`).
        local_name: Local variable identifier (e.g. `'w'`, `'b'`, `'scale'`).

    Returns:
        Resolved `JaxArray` parameter leaf.
    """
    scoped = f"{prefix}{local_name}"
    if scoped in params:
        return params[scoped]
    if local_name in params:
        return params[local_name]
    raise_pax_domain_error(
        LayerParameterDomainFault(
            layer_name="praxis_to_jax_callable",
            param_name=scoped,
            constraint=f"Missing parameter {scoped!r} in functional parameter dictionary.",
            is_key_error=True,
        )
    )


def ensure_jax_array(val: JaxArray | CompilerTensor | JaxArrayProtocol | JaxPyTree) -> JaxArray:
    """Narrow a `zero_jax.numpy` or compiler operation output to a concrete `JaxArray` (`ndarray`).

    Args:
        val: Raw output returned by a `zero_jax.numpy`, compiler, or `zero_jax` transform call.

    Returns:
        Concrete `JaxArray` instance.
    """
    if isinstance(val, JaxArray):
        return val
    if isinstance(val, CompilerTensor):
        return JaxArray(val)
    if isinstance(val, (int, float, bool)):
        return Tensor((float(val),), ()).to_jax()
    return Tensor((0.0,), ()).to_jax()


def jax_scalar_to_float(val: JaxArray | JaxArrayProtocol | JaxPyTree) -> float:
    """Extract a Python `float` scalar from a 0D `JaxArray` or numeric PyTree leaf.

    Args:
        val: Scalar `JaxArray` or numeric scalar value.

    Returns:
        Extracted Python `float`.
    """
    if isinstance(val, JaxArray):
        raw = val.tolist()
        if isinstance(raw, (int, float, bool)):
            return float(raw)
        if isinstance(raw, list) and raw and isinstance(raw[0], (int, float, bool)):
            return float(raw[0])
        return 0.0
    if isinstance(val, (int, float, bool)):
        return float(val)
    return 0.0


def _apply_jax_activation(layer: BasePraxisLayer, x: JaxArray) -> JaxArray | None:
    """Evaluate a stateless Praxis activation `layer` on `x` using traceable `zero_jax.numpy` ops.

    Args:
        layer: Candidate Praxis activation layer.
        x: Input `JaxArray`.

    Returns:
        Activated `JaxArray` if `layer` is a recognized activation class, else `None`.
    """
    if isinstance(layer, ReLU):
        return ensure_jax_array(jnp.maximum(x, 0.0))
    if isinstance(layer, ReLU6):
        return ensure_jax_array(jnp.minimum(ensure_jax_array(jnp.maximum(x, 0.0)), 6.0))
    if isinstance(layer, SquaredReLU):
        r = ensure_jax_array(jnp.maximum(x, 0.0))
        return ensure_jax_array(r * r)
    if isinstance(layer, CubedReLU):
        r = ensure_jax_array(jnp.maximum(x, 0.0))
        return ensure_jax_array(ensure_jax_array(r * r) * r)
    if isinstance(layer, LeakyReLU):
        return ensure_jax_array(jnp.where(x >= 0.0, x, ensure_jax_array(x * layer.negative_slope)))
    if isinstance(layer, ELU):
        exp_m1 = ensure_jax_array(ensure_jax_array(jnp.exp(x)) - 1.0)
        return ensure_jax_array(jnp.where(x > 0.0, x, ensure_jax_array(exp_m1 * layer.alpha)))
    if isinstance(layer, Tanh):
        return ensure_jax_array(jnp.tanh(x))
    if isinstance(layer, Sigmoid):
        denom = ensure_jax_array(1.0 + ensure_jax_array(jnp.exp(ensure_jax_array(-x))))
        return ensure_jax_array(1.0 / denom)
    if isinstance(layer, (SiLU, Swish)):
        denom = ensure_jax_array(1.0 + ensure_jax_array(jnp.exp(ensure_jax_array(-x))))
        return ensure_jax_array(x / denom)
    if isinstance(layer, GELU):
        x3 = ensure_jax_array(ensure_jax_array(x * x) * x)
        inner = ensure_jax_array(
            0.7978845608028654 * ensure_jax_array(x + ensure_jax_array(0.044715 * x3))
        )
        t_val = ensure_jax_array(jnp.tanh(inner))
        cdf = ensure_jax_array(0.5 * ensure_jax_array(1.0 + t_val))
        return ensure_jax_array(x * cdf)
    if isinstance(layer, (Identity, IdentityNorm)):
        return x
    return None


def _eval_jax_sublayer(
    layer: BasePraxisLayer,
    params: Mapping[str, JaxArray],
    x: JaxArray,
    prefix: str,
) -> JaxArray | None:
    """Recursively evaluate `layer` using traceable `zero_jax.numpy` operations when supported.

    Supports `Linear`, `Bias`, `FeedForward`, `MLPBlock`, `Sequential`, `LayerNorm`,
    `RmsNorm`, `RmsNormNoScale`, `Embedding`, and all stateless `BaseActivation` subclasses
    so `zero_jax.value_and_grad`, `zero_jax.jit`, and `zero_jax.vmap` trace through the
    `ml_switcheroo_compiler` reverse-mode autodiff tape directly.

    Args:
        layer: Praxis layer to evaluate functionally.
        params: Mapping of scoped parameter names to `JaxArray` values.
        x: Input `JaxArray` (or integer token IDs for `Embedding`).
        prefix: Active slash-delimited scope prefix.

    Returns:
        Traceable `JaxArray` result if `layer` is composed of native `jnp`-traceable blocks,
        or `None` to trigger universal Praxis fallback evaluation.
    """
    act_out = _apply_jax_activation(layer, x)
    if act_out is not None:
        return act_out

    if isinstance(layer, Linear):
        w = _lookup_scoped_param(params, prefix, "w")
        return ensure_jax_array(jnp.matmul(x, w))

    if isinstance(layer, Bias):
        b = _lookup_scoped_param(params, prefix, "b")
        return ensure_jax_array(x + b)

    if isinstance(layer, Embedding):
        emb_var = _lookup_scoped_param(params, prefix, "w")
        out = ensure_jax_array(emb_var[x])
        if layer.scale_sqrt_depth:
            depth = float(emb_var.shape[-1])
            out = ensure_jax_array(out * (depth**0.5))
        return out

    if isinstance(layer, LayerNorm):
        mu = ensure_jax_array(jnp.mean(x, axis=-1, keepdims=True))
        centered = ensure_jax_array(x - mu)
        var_val = ensure_jax_array(
            jnp.mean(ensure_jax_array(centered * centered), axis=-1, keepdims=True)
        )
        denom = ensure_jax_array(jnp.sqrt(ensure_jax_array(var_val + layer.epsilon)))
        normed = ensure_jax_array(centered / denom)
        if layer.use_scale:
            scale = _lookup_scoped_param(params, prefix, "scale")
            mult = scale if layer.direct_scale else ensure_jax_array(1.0 + scale)
            normed = ensure_jax_array(normed * mult)
        if layer.use_bias:
            bias = _lookup_scoped_param(params, prefix, "bias")
            normed = ensure_jax_array(normed + bias)
        return normed

    if isinstance(layer, RmsNormNoScale):
        ms = ensure_jax_array(jnp.mean(ensure_jax_array(x * x), axis=-1, keepdims=True))
        denom = ensure_jax_array(jnp.sqrt(ensure_jax_array(ms + layer.epsilon)))
        return ensure_jax_array(x / denom)

    if isinstance(layer, RmsNorm):
        ms = ensure_jax_array(jnp.mean(ensure_jax_array(x * x), axis=-1, keepdims=True))
        denom = ensure_jax_array(jnp.sqrt(ensure_jax_array(ms + layer.epsilon)))
        normed = ensure_jax_array(x / denom)
        scale = _lookup_scoped_param(params, prefix, "scale")
        mult = scale if layer.direct_scale else ensure_jax_array(1.0 + scale)
        return ensure_jax_array(normed * mult)

    if isinstance(layer, FeedForward):
        layer.setup()
        w = _lookup_scoped_param(params, prefix, "linear/w")
        cur = ensure_jax_array(jnp.matmul(x, w))
        if layer.has_bias:
            b = _lookup_scoped_param(params, prefix, "bias/b")
            cur = ensure_jax_array(cur + b)
        act_sub = layer.sublayers.get("activation")
        if isinstance(act_sub, BasePraxisLayer):
            return _eval_jax_sublayer(act_sub, params, cur, f"{prefix}activation/")
        return None

    if isinstance(layer, (Sequential, MLPBlock)):
        layer.setup()
        cur = x
        for sub_name, sub_layer in layer.sublayers.items():
            if not isinstance(sub_layer, BasePraxisLayer):
                return None
            next_val = _eval_jax_sublayer(sub_layer, params, cur, f"{prefix}{sub_name}/")
            if next_val is None:
                return None
            cur = next_val
        return cur

    return None


def praxis_to_jax_callable(
    layer: BasePraxisLayer,
) -> Callable[[Mapping[str, JaxArray], JaxArray], JaxArray]:
    """Lift a `BasePraxisLayer` into a pure functional `(params, inputs) -> JaxArray` callable.

    Uses direct `zero_jax.numpy` AD-traceable evaluation for standard neural blocks and
    falls back cleanly to `bind_jax_params` + `layer(inputs)` for specialized Praxis layers.

    Args:
        layer: Praxis layer to wrap functionally.

    Returns:
        Pure `(params, inputs) -> JaxArray` callable compatible with `zero_jax.jit`,
        `zero_jax.vmap`, and `zero_jax.value_and_grad`.
    """

    def _apply(params: Mapping[str, JaxArray], inputs: JaxArray) -> JaxArray:
        """Evaluate `layer` functionally at `(params, inputs)`.

        Args:
            params: Scoped `JaxArray` parameter dictionary.
            inputs: Input batch `JaxArray`.

        Returns:
            Forward pass output `JaxArray`.
        """
        fast_out = _eval_jax_sublayer(layer, params, inputs, prefix="")
        if fast_out is not None:
            return fast_out
        bind_jax_params(layer, params)
        eager_out = layer(inputs)
        return eager_out.to_jax()

    return _apply


def compute_jax_value_and_grad(
    loss_fn: Callable[[dict[str, JaxArray]], JaxArray],
    params: Mapping[str, JaxArray],
) -> tuple[float, dict[str, JaxArray]]:
    """Evaluate scalar `loss` and parameter gradients `dict[str, JaxArray]` via `zero_jax.value_and_grad`.

    Args:
        loss_fn: Differentiable scalar objective mapping `dict[str, JaxArray]` to a scalar `JaxArray`.
        params: Current parameter dictionary.

    Returns:
        Pair `(loss_scalar, grads_dict)` validated finite via `zero_chex.assert_tree_all_finite`.
    """
    param_dict: dict[str, JaxArray] = dict(params)

    def _variadic_loss(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Variadic PyTree adapter invoking `loss_fn` on the parameter mapping argument.

        Args:
            *args: Positional PyTree arguments (`args[0]` is `dict[str, JaxArray]`).
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Scalar loss `JaxArray` as a `JaxPyTree`.
        """
        _ = kwargs
        first = args[0]
        assert isinstance(first, Mapping)
        typed_p: dict[str, JaxArray] = {str(k): ensure_jax_array(v) for k, v in first.items()}
        return loss_fn(typed_p)

    vag_fn = zero_jax.value_and_grad(_variadic_loss)
    loss_val, raw_grads = vag_fn(param_dict)
    scalar_loss = jax_scalar_to_float(loss_val)
    assert isinstance(raw_grads, Mapping)
    grads_dict: dict[str, JaxArray] = {}
    for k, v in raw_grads.items():
        ks = str(k)
        g_arr = ensure_jax_array(v)
        if str(g_arr.dtype) != str(param_dict[ks].dtype):
            g_arr = ensure_jax_array(g_arr.astype(str(param_dict[ks].dtype)))
        grads_dict[ks] = g_arr
    zero_chex.assert_tree_all_finite(grads_dict)
    return scalar_loss, grads_dict


__all__ = [
    "assert_layer_tensor_rank",
    "bind_jax_params",
    "compute_jax_value_and_grad",
    "ensure_jax_array",
    "extract_jax_params",
    "extract_regularization_mask",
    "jax_scalar_to_float",
    "praxis_to_jax_callable",
    "validate_param_tree",
]
