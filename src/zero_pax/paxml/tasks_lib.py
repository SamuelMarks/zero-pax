"""Pax single-task experiment configuration, loss objectives, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import zero_optax
from zero_jax import numpy as jnp
from zero_jax.numpy import ndarray as JaxArray

from zero_pax.paxml.learners import LearnerConfig
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.trees import ensure_jax_array
from zero_pax.types import PaxConfig

LossKind = Literal["mse", "cross_entropy"]


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Immutable scalar evaluation or training step summary record.

    Attributes:
        loss: Mean batch loss value.
        accuracy: Optional classification accuracy in `[0.0, 1.0]` (`None` for regression).
        num_examples: Number of examples evaluated in the batch or dataset.
        step: Training step counter associated with the metrics.
    """

    loss: float
    accuracy: float | None
    num_examples: int
    step: int


@dataclass(frozen=True, slots=True)
class SingleTaskConfig:
    """Top-level Pax task configuration binding a Praxis model template to a `LearnerConfig`.

    Attributes:
        model: `PaxConfig[BasePraxisLayer]` template or instantiated `BasePraxisLayer`.
        learner: `LearnerConfig` specifying optimizer, schedule, clipping, and weight decay.
        loss_type: Objective family (`'mse'` or `'cross_entropy'`).
        seed: Deterministic integer seed used for `zero_jax.random.PRNGKey` parameter initialization.
    """

    model: PaxConfig[BasePraxisLayer] | BasePraxisLayer
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    loss_type: LossKind = "mse"
    seed: int = 0

    def instantiate_model(self) -> BasePraxisLayer:
        """Instantiate or clone the configured Praxis model layer.

        Returns:
            Concrete `BasePraxisLayer` ready for initialization and training.
        """
        if isinstance(self.model, PaxConfig):
            return self.model.clone().instantiate()
        return self.model.model_copy(deep=True)


def compute_task_loss(
    predictions: JaxArray,
    targets: JaxArray,
    loss_type: LossKind = "mse",
) -> JaxArray:
    """Compute a differentiable mean batch loss `JaxArray` using `zero_optax.losses`.

    Args:
        predictions: Model forward predictions or logits `JaxArray`.
        targets: Ground-truth regression targets or integer class labels `JaxArray`.
        loss_type: Objective family (`'mse'` or `'cross_entropy'`).

    Returns:
        Scalar mean loss `JaxArray` traceable by `zero_jax.value_and_grad`.
    """
    if loss_type == "cross_entropy":
        per_example = zero_optax.softmax_cross_entropy_with_integer_labels(predictions, targets)
        return ensure_jax_array(jnp.mean(per_example))
    sq_err = zero_optax.squared_error(predictions, targets)
    return ensure_jax_array(jnp.mean(sq_err))


def compute_classification_accuracy(logits: JaxArray, targets: JaxArray) -> float:
    """Compute top-1 classification accuracy in `[0.0, 1.0]` for `logits` against integer `targets`.

    Args:
        logits: Predicted class score matrix of shape `[B, C]`.
        targets: Ground-truth integer class indices of shape `[B]`.

    Returns:
        Mean classification accuracy as a Python `float`.
    """
    pred_ids = ensure_jax_array(jnp.argmax(logits, axis=-1))
    pred_list = pred_ids.tolist()
    tgt_list = targets.tolist()
    if isinstance(pred_list, list) and isinstance(tgt_list, list) and len(pred_list) > 0:
        matches = sum(1 for p, t in zip(pred_list, tgt_list, strict=True) if int(p) == int(t))
        return float(matches) / float(len(pred_list))
    return 0.0


__all__ = [
    "EvalMetrics",
    "LossKind",
    "SingleTaskConfig",
    "compute_classification_accuracy",
    "compute_task_loss",
]
