"""Immutable PyTree-compatible Pax TrainState container validated via zero-chex."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import zero_chex
import zero_optax
from zero_jax._types import PyTree as JaxPyTree
from zero_jax._types import TupleMappableDataclassProtocol
from zero_jax.numpy import ndarray as JaxArray
from zero_optax import OptState
from zero_optax._types import SerializedTensorLeaf, StateDictTree
from zero_orbax.types import PyTree as OrbaxPyTree

from zero_pax import _tensor_ops as _ops
from zero_pax._algebra.identifiers import validate_non_negative_step
from zero_pax._errors import raise_pax_boundary
from zero_pax.praxis.trees import ensure_jax_array
from zero_pax.types import Tensor


def _coerce_state_dict_tree(val: OrbaxPyTree) -> StateDictTree:
    """Narrow a deserialized `OrbaxPyTree` into a `zero_optax` `StateDictTree`.

    Args:
        val: Deserialized Orbax checkpoint node.

    Returns:
        Strictly-typed `StateDictTree` accepted by `zero_optax.opt_state_from_state_dict`.
    """
    if val is None or isinstance(val, (int, float, bool, str, SerializedTensorLeaf)):
        return val
    if isinstance(val, Mapping):
        return {str(k): _coerce_state_dict_tree(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_coerce_state_dict_tree(item) for item in val)
    if isinstance(val, list):
        return [_coerce_state_dict_tree(item) for item in val]
    return None


def _coerce_jax_mapping(raw: JaxPyTree) -> dict[str, JaxArray]:
    """Extract a `dict[str, JaxArray]` from an untyped PyTree mapping node.

    Args:
        raw: Candidate mapping PyTree node.

    Returns:
        Normalized `dict[str, JaxArray]` containing only `JaxArray` leaves.
    """
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, JaxArray] = {}
    for k, v in raw.items():
        if isinstance(v, JaxArray):
            out[str(k)] = v
    return out


@dataclass(frozen=True, slots=True)
class TrainState:
    """Immutable Pax training state grouping step count, model variables, and Optax state.

    Implements `zero_jax`'s `TupleMappableDataclassProtocol` (`to_tuple` / `from_tuple`)
    so `zero_jax.tree_util`, `zero_chex`, and `zero_orbax` traverse `TrainState` natively.

    Attributes:
        step: Non-negative integer training step counter.
        mdl_vars: Dictionary mapping scoped Praxis parameter names to `JaxArray` tensors.
        opt_states: `zero_optax.OptState` PyTree tracking optimizer momenta and schedule counts.
        extra_state: Optional dictionary of auxiliary non-trainable `JaxArray` buffers.
    """

    step: int
    mdl_vars: dict[str, JaxArray]
    opt_states: OptState
    extra_state: dict[str, JaxArray] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate `step >= 0` and finiteness of `mdl_vars` and `extra_state` via `zero_chex`."""
        _ = raise_pax_boundary(
            validate_non_negative_step(self.step, layer_name="TrainState", param_name="step")
        )
        zero_chex.assert_scalar_non_negative(self.step)
        is_traced = (not _ops.get_eager_mode()) or any(
            _ops.is_traced_tensor(Tensor.from_jax(v)) for v in self.mdl_vars.values()
        )
        if not is_traced:
            zero_chex.assert_tree_all_finite(self.mdl_vars)
            if self.extra_state:
                zero_chex.assert_tree_all_finite(self.extra_state)

    def to_pax_tensors(self) -> dict[str, Tensor]:
        """Convert `self.mdl_vars` into a dictionary of `zero_pax.Tensor` parameters.

        Returns:
            Dictionary mapping scoped parameter names to `zero_pax.Tensor` instances.
        """
        return {name: Tensor.from_jax(arr) for name, arr in self.mdl_vars.items()}

    def replace_step_and_vars(
        self,
        *,
        step: int,
        mdl_vars: Mapping[str, JaxArray],
        opt_states: OptState,
        extra_state: Mapping[str, JaxArray] | None = None,
    ) -> TrainState:
        """Return a new validated `TrainState` with updated `step`, `mdl_vars`, and `opt_states`.

        Args:
            step: Updated non-negative step count.
            mdl_vars: Updated trainable model variable dictionary.
            opt_states: Updated `zero_optax` optimizer state.
            extra_state: Optional updated extra buffer dictionary (retains existing when `None`).

        Returns:
            Newly constructed and validated `TrainState`.
        """
        zero_chex.assert_trees_all_equal_shapes_and_dtypes(dict(mdl_vars), self.mdl_vars)
        next_extra = dict(extra_state) if extra_state is not None else dict(self.extra_state)
        updated = TrainState(
            step=step,
            mdl_vars=dict(mdl_vars),
            opt_states=opt_states,
            extra_state=next_extra,
        )
        updated.validate()
        return updated

    def to_tuple(self) -> tuple[tuple[JaxPyTree, ...], tuple[str, ...]]:
        """Serialize `TrainState` fields for `zero_jax.tree_util` PyTree flattening.

        Returns:
            Pair `((step, mdl_vars, extra_state), ('step', 'mdl_vars', 'extra_state'))`.
        """
        mdl_tree: dict[str, JaxPyTree] = dict(self.mdl_vars)
        extra_tree: dict[str, JaxPyTree] = dict(self.extra_state)
        return (
            (self.step, mdl_tree, extra_tree),
            ("step", "mdl_vars", "extra_state"),
        )

    @classmethod
    def from_tuple(
        cls,
        args: tuple[tuple[JaxPyTree, ...], tuple[str, ...]],
    ) -> TupleMappableDataclassProtocol:
        """Reconstruct a `TrainState` from `(field_values, field_names)` PyTree leaves.

        Args:
            args: Tuple pairing `(field_values, field_names)`.

        Returns:
            Reconstructed `TrainState` instance.
        """
        values, _ = args
        step_val = int(values[0]) if len(values) >= 1 and isinstance(values[0], int) else 0
        mdl_val = _coerce_jax_mapping(values[1]) if len(values) >= 2 else {}
        extra_val = _coerce_jax_mapping(values[2]) if len(values) >= 3 else {}
        return cls(
            step=step_val,
            mdl_vars=mdl_val,
            opt_states=zero_optax.EmptyState(),
            extra_state=extra_val,
        )

    def to_orbax_state_dict(self) -> dict[str, OrbaxPyTree]:
        """Convert `TrainState` into an Orbax-serializable state dictionary.

        Uses `zero_optax.opt_state_to_state_dict` so nested `OptState` dataclasses and
        namedtuples round-trip cleanly through `zero_orbax.checkpoint`.

        Returns:
            Dictionary suitable for `zero_orbax.checkpoint.StandardCheckpointHandler`.
        """
        mdl_payload: dict[str, OrbaxPyTree] = {
            k: Tensor.from_jax(v).tolist() for k, v in sorted(self.mdl_vars.items())
        }
        mdl_dtypes: dict[str, OrbaxPyTree] = {
            k: str(v.dtype) for k, v in sorted(self.mdl_vars.items())
        }
        extra_payload: dict[str, OrbaxPyTree] = {
            k: Tensor.from_jax(v).tolist() for k, v in sorted(self.extra_state.items())
        }
        opt_payload = zero_optax.opt_state_to_state_dict(self.opt_states)
        return {
            "step": int(self.step),
            "mdl_vars": mdl_payload,
            "mdl_dtypes": mdl_dtypes,
            "opt_states": opt_payload,
            "extra_state": extra_payload,
        }

    @classmethod
    def from_orbax_state_dict(
        cls,
        raw: Mapping[str, OrbaxPyTree],
        template: TrainState,
    ) -> TrainState:
        """Restore a `TrainState` from an Orbax state dictionary and `template` structure.

        Args:
            raw: Deserialized dictionary produced by `zero_orbax.checkpoint`.
            template: Reference `TrainState` providing `OptState` structure and dtypes.

        Returns:
            Restored and `zero_chex`-validated `TrainState`.
        """
        from zero_jax import numpy as jnp

        raw_step = raw.get("step", template.step)
        step_int = int(raw_step) if isinstance(raw_step, (int, float)) else template.step

        raw_mdl = raw.get("mdl_vars")
        restored_mdl: dict[str, JaxArray] = {}
        for key, tmpl_arr in template.mdl_vars.items():
            if isinstance(raw_mdl, Mapping) and key in raw_mdl:
                item_val = raw_mdl[key]
                coerced = ensure_jax_array(jnp.asarray(item_val, dtype=str(tmpl_arr.dtype)))
                restored_mdl[key] = coerced.reshape(tmpl_arr.shape)
            else:
                restored_mdl[key] = tmpl_arr

        raw_extra = raw.get("extra_state")
        restored_extra: dict[str, JaxArray] = {}
        for key, tmpl_arr in template.extra_state.items():
            if isinstance(raw_extra, Mapping) and key in raw_extra:
                item_val = raw_extra[key]
                coerced = ensure_jax_array(jnp.asarray(item_val, dtype=str(tmpl_arr.dtype)))
                restored_extra[key] = coerced.reshape(tmpl_arr.shape)
            else:
                restored_extra[key] = tmpl_arr

        raw_opt = raw.get("opt_states")
        restored_opt: OptState = (
            zero_optax.opt_state_from_state_dict(
                template.opt_states,
                _coerce_state_dict_tree(raw_opt),
            )
            if raw_opt is not None
            else template.opt_states
        )
        restored = cls(
            step=step_int,
            mdl_vars=restored_mdl,
            opt_states=restored_opt,
            extra_state=restored_extra,
        )
        restored.validate()
        zero_chex.assert_trees_all_equal_shapes_and_dtypes(restored.mdl_vars, template.mdl_vars)
        return restored


__all__ = [
    "TrainState",
]
