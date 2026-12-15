"""PyTree parameter extraction, zero-chex validation, and zero-copy compiler autodiff bridges for Praxis."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import zero_chex
import zero_jax
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from zero_jax import random as jax_random
from zero_jax._types import ArrayProtocol as JaxArrayProtocol
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy import ndarray as JaxArray

from zero_pax import _tensor_ops as _ops
from zero_pax._errors import LayerParameterDomainFault, raise_pax_domain_error
from zero_pax.praxis.base import BasePraxisLayer, capture_functional_buffer_updates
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
    layer._ensure_setup()
    if sample_inputs is not None:
        _ = layer(sample_inputs)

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
    layer._ensure_setup()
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
    """Bind a flat scoped parameter dictionary into `layer` and its nested `sublayers` with zero copies.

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
    """Extract a Python `float` scalar from a 0D `JaxArray` in eager mode (returning `0.0` when AoT-traced).

    Args:
        val: Scalar `JaxArray` or numeric scalar value.

    Returns:
        Extracted Python `float` in eager mode, or `0.0` when symbolic tracing is active.
    """
    if isinstance(val, JaxArray):
        if (not _ops.get_eager_mode()) or _ops.is_traced_tensor(Tensor.from_jax(val)):
            return 0.0
        raw = val.tolist()
        if isinstance(raw, (int, float, bool)):
            return float(raw)
        if isinstance(raw, list) and raw and isinstance(raw[0], (int, float, bool)):
            return float(raw[0])
        return 0.0
    if isinstance(val, (int, float, bool)):
        return float(val)
    return 0.0


def _snapshot_layer_hierarchy(
    layer: BasePraxisLayer,
) -> list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]]:
    """Snapshot `params` and `non_trainable_buffers` mappings across `layer` and all child sublayers.

    Args:
        layer: Root `BasePraxisLayer` to snapshot.

    Returns:
        Ordered list of `(sublayer, saved_params, saved_buffers)` triples.
    """
    records: list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]] = [
        (layer, dict(layer.params), dict(layer.non_trainable_buffers))
    ]
    for sub in layer.sublayers.values():
        if isinstance(sub, BasePraxisLayer):
            records.extend(_snapshot_layer_hierarchy(sub))
    return records


def _restore_layer_hierarchy(
    snapshot: list[tuple[BasePraxisLayer, dict[str, BaseParameter], dict[str, BaseParameter]]],
) -> None:
    """Restore `params` and `non_trainable_buffers` across a previously snapshotted layer hierarchy.

    Args:
        snapshot: Snapshot list returned by `_snapshot_layer_hierarchy`.
    """
    for node, saved_params, saved_buffers in snapshot:
        node.params = saved_params
        node.non_trainable_buffers = saved_buffers


def praxis_to_jax_callable(
    layer: BasePraxisLayer,
) -> Callable[[Mapping[str, JaxArray], JaxArray], JaxArray]:
    """Lift any `BasePraxisLayer` into a pure, zero-copy `(params, inputs) -> JaxArray` callable.

    Executes directly on `CompilerTensor`-backed `zero_pax.Tensor`s without `.tolist()` copies,
    enabling `zero_jax.value_and_grad`, `zero_jax.jit`, `zero_jax.vmap`, and AoT `ProvenGraph`
    compilation across all 108 Praxis layer classes.

    Args:
        layer: Praxis layer to wrap functionally.

    Returns:
        Pure `(params, inputs) -> JaxArray` callable.
    """

    def _apply(params: Mapping[str, JaxArray], inputs: JaxArray) -> JaxArray:
        """Evaluate `layer` functionally at `(params, inputs)` with zero host copies.

        Args:
            params: Scoped `JaxArray` parameter dictionary.
            inputs: Input batch `JaxArray`.

        Returns:
            Forward pass output `JaxArray`.
        """
        discovered = _collect_scoped_tensors(layer, prefix="")
        resolved_params: dict[str, JaxArray] = {}
        for scoped_key in discovered:
            if "/" in scoped_key:
                pfx_part, local_part = scoped_key.rsplit("/", 1)
                resolved_params[scoped_key] = _lookup_scoped_param(
                    params,
                    f"{pfx_part}/",
                    local_part,
                )
            else:
                resolved_params[scoped_key] = _lookup_scoped_param(params, "", scoped_key)
        for extra_k, extra_v in params.items():
            if extra_k not in resolved_params:
                resolved_params[str(extra_k)] = extra_v

        saved_state = _snapshot_layer_hierarchy(layer)
        try:
            bind_jax_params(layer, resolved_params)
            with capture_functional_buffer_updates():
                out_t = layer(Tensor.from_jax(inputs))
            return out_t.to_jax()
        finally:
            _restore_layer_hierarchy(saved_state)

    return _apply


def compute_jax_value_and_grad(
    loss_fn: Callable[[dict[str, JaxArray]], JaxArray],
    params: Mapping[str, JaxArray],
) -> tuple[float, dict[str, JaxArray]]:
    """Evaluate scalar `loss` and parameter gradients `dict[str, JaxArray]` via `zero_jax.value_and_grad`.

    Avoids `.tolist()` (`jax_scalar_to_float` and eager `zero_chex` finiteness materialization)
    automatically when running under AoT symbolic graph tracing.

    Args:
        loss_fn: Differentiable scalar objective mapping `dict[str, JaxArray]` to a scalar `JaxArray`.
        params: Current parameter dictionary.

    Returns:
        Pair `(loss_scalar, grads_dict)` validated finite in eager mode.
    """
    param_dict: dict[str, JaxArray] = dict(params)

    vag_fn = zero_jax.value_and_grad(loss_fn)
    loss_val, raw_grads = vag_fn(dict(param_dict))
    scalar_loss = jax_scalar_to_float(loss_val)
    grads_dict: dict[str, JaxArray] = {}
    has_traced_grad = not _ops.get_eager_mode()
    for k, v in raw_grads.items():
        ks = str(k)
        g_arr = ensure_jax_array(v)
        if str(g_arr.dtype) != str(param_dict[ks].dtype):
            g_arr = ensure_jax_array(g_arr.astype(str(param_dict[ks].dtype)))
        has_traced_grad = has_traced_grad or _ops.is_traced_tensor(Tensor.from_jax(g_arr))
        grads_dict[ks] = g_arr
    if not has_traced_grad:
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
