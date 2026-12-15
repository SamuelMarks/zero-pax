"""Pax Learners composing zero-optax schedules, gradient clipping, masked weight decay, and optimizers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import zero_chex
import zero_optax
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy import ndarray as JaxArray
from zero_optax import GradientTransformation, OptState, Schedule
from zero_optax._types import MaskTree

from zero_pax import _tensor_ops as _ops
from zero_pax._errors import LayerParameterDomainFault, raise_pax_domain_error
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.trees import (
    ensure_jax_array,
    extract_regularization_mask,
    jax_scalar_to_float,
)
from zero_pax.types import Tensor

ScheduleKind = Literal["constant", "linear", "exponential", "warmup_cosine"]
OptimizerKind = Literal["adamw", "adafactor", "sgd", "lion"]


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    """Configuration record building `zero_optax` learning-rate schedules.

    Attributes:
        kind: Schedule family (`'constant'`, `'linear'`, `'exponential'`, or `'warmup_cosine'`).
        learning_rate: Peak or constant learning rate scalar (`> 0.0`).
        init_value: Initial warmup learning rate (`>= 0.0`).
        warmup_steps: Number of linear warmup steps (`>= 0`).
        decay_steps: Positive decay horizon in steps (`>= 1`).
        end_value: Asymptotic or final learning rate (`>= 0.0`).
        decay_rate: Multiplicative factor for `'exponential'` decay in `(0.0, 1.0]`.
    """

    kind: ScheduleKind = "warmup_cosine"
    learning_rate: float = 1e-2
    init_value: float = 0.0
    warmup_steps: int = 5
    decay_steps: int = 100
    end_value: float = 0.0
    decay_rate: float = 0.95

    def build_schedule(self) -> Schedule:
        """Validate schedule hyperparameters and construct a `zero_optax.Schedule` callable.

        Returns:
            Callable `zero_optax.Schedule` mapping step count to learning rate.
        """
        if self.learning_rate <= 0.0:
            raise_pax_domain_error(
                LayerParameterDomainFault(
                    layer_name="ScheduleConfig",
                    param_name="learning_rate",
                    constraint=f"learning_rate must be > 0, got {self.learning_rate}.",
                )
            )
        if self.decay_steps < 1:
            raise_pax_domain_error(
                LayerParameterDomainFault(
                    layer_name="ScheduleConfig",
                    param_name="decay_steps",
                    constraint=f"decay_steps must be >= 1, got {self.decay_steps}.",
                )
            )
        if self.warmup_steps < 0:
            raise_pax_domain_error(
                LayerParameterDomainFault(
                    layer_name="ScheduleConfig",
                    param_name="warmup_steps",
                    constraint=f"warmup_steps must be >= 0, got {self.warmup_steps}.",
                )
            )
        if self.kind == "constant":
            return zero_optax.constant_schedule(self.learning_rate)
        if self.kind == "linear":
            return zero_optax.linear_schedule(
                init_value=self.learning_rate,
                end_value=self.end_value,
                transition_steps=self.decay_steps,
            )
        if self.kind == "exponential":
            return zero_optax.exponential_decay(
                init_value=self.learning_rate,
                transition_steps=self.decay_steps,
                decay_rate=self.decay_rate,
                end_value=self.end_value,
            )
        total_decay = max(self.warmup_steps + 1, self.decay_steps)
        return zero_optax.warmup_cosine_decay_schedule(
            init_value=self.init_value,
            peak_value=self.learning_rate,
            warmup_steps=self.warmup_steps,
            decay_steps=total_decay,
            end_value=self.end_value,
        )


@dataclass(frozen=True, slots=True)
class LearnerConfig:
    """Configuration record for a Pax `PaxLearner` optimization pipeline.

    Attributes:
        optimizer: Core optimizer family (`'adamw'`, `'adafactor'`, `'sgd'`, or `'lion'`).
        schedule: Learning-rate schedule configuration.
        weight_decay: Decoupled L2 weight decay coefficient (`>= 0.0`).
        clip_gradient_norm_to_value: Optional global L2 norm clipping threshold (`> 0.0`).
        b1: First-moment momentum decay rate in `[0.0, 1.0)`.
        b2: Second-moment variance decay rate in `[0.0, 1.0)`.
        eps: Numerical stability epsilon (`> 0.0`).
    """

    optimizer: OptimizerKind = "adamw"
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    weight_decay: float = 0.0
    clip_gradient_norm_to_value: float | None = 1.0
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8


class PaxLearner:
    """Pax optimization learner chaining `zero_optax` clipping, masked weight decay, and optimizers.

    Attributes:
        config: Immutable `LearnerConfig` specifying the optimizer, schedule, and regularization.
        schedule: Constructed `zero_optax.Schedule` learning-rate schedule.
        transformation: Composed `zero_optax.GradientTransformation` pipeline.
    """

    config: LearnerConfig
    schedule: Schedule
    transformation: GradientTransformation[OptState]

    def __init__(
        self,
        config: LearnerConfig | None = None,
        *,
        layer: BasePraxisLayer | None = None,
    ) -> None:
        """Initialize `PaxLearner` from `config` and optional `layer` regularization metadata.

        Args:
            config: Optional `LearnerConfig` (defaults to `LearnerConfig()`).
            layer: Optional `BasePraxisLayer` whose `skip_lp_regularization` flags mask weight decay.
        """
        self.config = config if config is not None else LearnerConfig()
        if self.config.weight_decay < 0.0:
            raise_pax_domain_error(
                LayerParameterDomainFault(
                    layer_name="PaxLearner",
                    param_name="weight_decay",
                    constraint=f"weight_decay must be >= 0.0, got {self.config.weight_decay}.",
                )
            )
        self.schedule = self.config.schedule.build_schedule()
        self._layer = layer
        self.transformation = self._build_transformation()

    def _build_transformation(self) -> GradientTransformation[OptState]:
        """Compose the `zero_optax.GradientTransformation` chain for `self.config`.

        Returns:
            Chained `GradientTransformation`.
        """
        stages: list[GradientTransformation[OptState]] = []
        clip_norm = self.config.clip_gradient_norm_to_value
        if clip_norm is not None:
            if clip_norm <= 0.0:
                raise_pax_domain_error(
                    LayerParameterDomainFault(
                        layer_name="PaxLearner",
                        param_name="clip_gradient_norm_to_value",
                        constraint=f"clip_gradient_norm_to_value must be > 0, got {clip_norm}.",
                    )
                )
            stages.append(zero_optax.clip_by_global_norm(clip_norm))

        if self.config.weight_decay > 0.0 and self._layer is not None:
            ref_layer = self._layer

            def _mask_fn(params_tree: zero_optax.Params) -> MaskTree:
                """Build a boolean PyTree mask honoring `skip_lp_regularization` on `ref_layer`.

                Args:
                    params_tree: Parameter mapping passed by `zero_optax.masked`.

                Returns:
                    Dictionary of booleans matching `params_tree` keys.
                """
                p_map: Mapping[str, JaxPyTree] = (
                    params_tree if isinstance(params_tree, Mapping) else {}
                )
                typed_map: dict[str, JaxArray] = {
                    str(k): ensure_jax_array(v) for k, v in p_map.items()
                }
                raw_mask = extract_regularization_mask(ref_layer, typed_map)
                mask_tree: dict[str, MaskTree] = {k: bool(v) for k, v in raw_mask.items()}
                return mask_tree

            stages.append(
                zero_optax.masked(
                    zero_optax.add_decayed_weights(self.config.weight_decay),
                    _mask_fn,
                )
            )
            effective_wd = 0.0
        else:
            effective_wd = self.config.weight_decay

        opt_kind = self.config.optimizer
        if opt_kind == "adamw":
            stages.append(
                zero_optax.adamw(
                    learning_rate=self.schedule,
                    b1=self.config.b1,
                    b2=self.config.b2,
                    eps=self.config.eps,
                    weight_decay=effective_wd,
                )
            )
        elif opt_kind == "adafactor":
            stages.append(
                zero_optax.adafactor(
                    learning_rate=self.schedule,
                    weight_decay_rate=effective_wd if effective_wd > 0.0 else None,
                )
            )
        elif opt_kind == "lion":
            stages.append(
                zero_optax.lion(
                    learning_rate=self.schedule,
                    b1=self.config.b1,
                    b2=self.config.b2,
                    weight_decay=effective_wd,
                )
            )
        else:
            if effective_wd > 0.0:
                stages.append(zero_optax.add_decayed_weights(effective_wd))
            stages.append(
                zero_optax.sgd(
                    learning_rate=self.schedule,
                    momentum=self.config.b1 if self.config.b1 > 0.0 else None,
                )
            )
        return zero_optax.chain(*stages)

    def init(self, mdl_vars: Mapping[str, JaxArray]) -> OptState:
        """Initialize `zero_optax.OptState` for `mdl_vars`.

        Args:
            mdl_vars: Initial trainable parameter dictionary.

        Returns:
            Initialized `zero_optax.OptState`.
        """
        param_dict: dict[str, JaxArray] = dict(mdl_vars)
        zero_chex.assert_tree_all_finite(param_dict)
        return self.transformation.init(param_dict)

    def learning_rate_at(self, step: int) -> float:
        """Evaluate the configured learning-rate schedule at `step`.

        Args:
            step: Non-negative optimization step index.

        Returns:
            Learning rate scalar as a Python `float`.
        """
        val = self.schedule(step)
        return jax_scalar_to_float(val)

    def scale_gradients_and_apply(
        self,
        mdl_vars: Mapping[str, JaxArray],
        grads: Mapping[str, JaxArray],
        opt_state: OptState,
    ) -> tuple[dict[str, JaxArray], OptState]:
        """Transform `grads` via `self.transformation` and apply parameter updates via `zero_optax`.

        Args:
            mdl_vars: Current model parameter dictionary.
            grads: Parameter gradient dictionary matching `mdl_vars` structure and shapes.
            opt_state: Current `zero_optax.OptState`.

        Returns:
            Pair `(new_mdl_vars, new_opt_state)` validated finite via `zero_chex`.
        """
        params_dict: dict[str, JaxArray] = dict(mdl_vars)
        grads_dict: dict[str, JaxArray] = dict(grads)
        zero_chex.assert_trees_all_equal_shapes_and_dtypes(params_dict, grads_dict)
        is_traced = (not _ops.get_eager_mode()) or any(
            _ops.is_traced_tensor(Tensor.from_jax(g)) for g in grads_dict.values()
        )
        if not is_traced:
            zero_chex.assert_tree_all_finite(grads_dict)

        updates, next_opt_state = self.transformation.update(
            grads_dict,
            opt_state,
            params_dict,
        )
        applied_raw = zero_optax.apply_updates(params_dict, updates)
        applied_map: Mapping[str, JaxPyTree] = (
            applied_raw if isinstance(applied_raw, Mapping) else params_dict
        )
        new_vars: dict[str, JaxArray] = {}
        for k, v in applied_map.items():
            ks = str(k)
            arr_v = ensure_jax_array(v)
            target_dt = str(params_dict[ks].dtype)
            new_vars[ks] = arr_v.astype(target_dt) if str(arr_v.dtype) != target_dt else arr_v
        if not is_traced:
            zero_chex.assert_tree_all_finite(new_vars)
        zero_chex.assert_trees_all_equal_shapes_and_dtypes(new_vars, params_dict)
        return new_vars, next_opt_state


__all__ = [
    "LearnerConfig",
    "OptimizerKind",
    "PaxLearner",
    "ScheduleConfig",
    "ScheduleKind",
]
