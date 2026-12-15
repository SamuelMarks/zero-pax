"""End-to-end Pax training and evaluation loop orchestrating zero-jax, chex, optax, orbax, and grain."""

from __future__ import annotations

from collections.abc import Mapping

import zero_chex
import zero_jax
from zero_grain import DataLoaderIterator
from zero_grain._types import ElementTree
from zero_jax import random as jax_random
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.numpy import ndarray as JaxArray

from zero_pax import _tensor_ops as _ops
from zero_pax._algebra.identifiers import validate_positive_dim
from zero_pax._errors import PipelineInputDomainFault, raise_pax_boundary, raise_pax_domain_error
from zero_pax.paxml.checkpoints import PaxCheckpointManager
from zero_pax.paxml.input_pipelines import PaxGrainDataPipeline
from zero_pax.paxml.learners import PaxLearner
from zero_pax.paxml.tasks_lib import (
    EvalMetrics,
    LossKind,
    SingleTaskConfig,
    compute_classification_accuracy,
    compute_task_loss,
)
from zero_pax.paxml.train_states import TrainState
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.trees import (
    bind_jax_params,
    compute_jax_value_and_grad,
    ensure_jax_array,
    extract_jax_params,
    jax_scalar_to_float,
    praxis_to_jax_callable,
)
from zero_pax.types import Tensor


def _extract_inputs_and_targets(batch: Mapping[str, JaxArray]) -> tuple[JaxArray, JaxArray]:
    """Validate and unpack `'inputs'` and `'targets'` arrays from `batch`.

    Args:
        batch: Batch dictionary mapping `'inputs'` and `'targets'` to `JaxArray` tensors.

    Returns:
        Pair `(inputs, targets)` verified finite and batch-aligned via `zero_chex`.
    """
    if "inputs" not in batch or "targets" not in batch:
        raise_pax_domain_error(
            PipelineInputDomainFault(
                stage="train_step.batch",
                detail="Batch dictionary must contain both 'inputs' and 'targets' keys.",
            )
        )
    inputs = batch["inputs"]
    targets = batch["targets"]
    is_traced = (
        (not _ops.get_eager_mode())
        or _ops.is_traced_tensor(Tensor.from_jax(inputs))
        or _ops.is_traced_tensor(Tensor.from_jax(targets))
    )
    if not is_traced:
        zero_chex.assert_tree_all_finite({"inputs": inputs, "targets": targets})
    zero_chex.assert_equal_shape_prefix([inputs, targets], 1)
    return inputs, targets


def train_step(
    layer: BasePraxisLayer,
    learner: PaxLearner,
    state: TrainState,
    batch: Mapping[str, JaxArray],
    *,
    loss_type: LossKind = "mse",
) -> tuple[TrainState, EvalMetrics]:
    """Execute one differentiable Pax training step via `zero_jax.value_and_grad` and `zero_optax`.

    Args:
        layer: Praxis model layer defining the forward pass.
        learner: `PaxLearner` holding the `zero_optax` transformation and schedule.
        state: Current `TrainState`.
        batch: Input mini-batch mapping `'inputs'` and `'targets'` to `JaxArray` tensors.
        loss_type: Objective family (`'mse'` or `'cross_entropy'`).

    Returns:
        Pair `(updated_train_state, step_metrics)`.
    """
    state.validate()
    inputs, targets = _extract_inputs_and_targets(batch)
    forward_fn = praxis_to_jax_callable(layer)

    def _objective(params: dict[str, JaxArray]) -> JaxArray:
        """Compute scalar task loss for `params` on `(inputs, targets)`.

        Args:
            params: Candidate parameter dictionary.

        Returns:
            Scalar loss `JaxArray`.
        """
        preds = forward_fn(params, inputs)
        return compute_task_loss(preds, targets, loss_type=loss_type)

    loss_val, grads = compute_jax_value_and_grad(_objective, state.mdl_vars)
    next_vars, next_opt = learner.scale_gradients_and_apply(
        state.mdl_vars,
        grads,
        state.opt_states,
    )
    next_step = state.step + 1
    next_state = state.replace_step_and_vars(
        step=next_step,
        mdl_vars=next_vars,
        opt_states=next_opt,
    )

    acc: float | None = None
    is_traced_step = (not _ops.get_eager_mode()) or _ops.is_traced_tensor(Tensor.from_jax(inputs))
    if loss_type == "cross_entropy" and not is_traced_step:
        preds_eval = forward_fn(next_vars, inputs)
        acc = compute_classification_accuracy(preds_eval, targets)

    num_ex = inputs.shape[0]
    metrics = EvalMetrics(
        loss=loss_val,
        accuracy=acc,
        num_examples=num_ex,
        step=next_step,
    )
    return next_state, metrics


def eval_step(
    layer: BasePraxisLayer,
    state: TrainState,
    batch: Mapping[str, JaxArray],
    *,
    loss_type: LossKind = "mse",
) -> EvalMetrics:
    """Execute one JIT-compiled evaluation step via `zero_jax.jit` and `zero_optax.losses`.

    Args:
        layer: Praxis model layer defining the forward pass.
        state: `TrainState` supplying `mdl_vars` and `step`.
        batch: Evaluation mini-batch mapping `'inputs'` and `'targets'` to `JaxArray` tensors.
        loss_type: Objective family (`'mse'` or `'cross_entropy'`).

    Returns:
        `EvalMetrics` summary for `batch`.
    """
    state.validate()
    inputs, targets = _extract_inputs_and_targets(batch)
    forward_fn = praxis_to_jax_callable(layer)

    def _pure_infer(*args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Evaluate `forward_fn` with `state.mdl_vars` bound under `zero_jax.jit`.

        Args:
            *args: Positional PyTree arguments (`args[0]` is the input batch `JaxArray`).
            **kwargs: Unused keyword PyTree arguments.

        Returns:
            Predicted output `JaxArray` as a `JaxPyTree`.
        """
        _ = kwargs
        x_arr = ensure_jax_array(args[0])
        return forward_fn(state.mdl_vars, x_arr)

    jitted_infer = zero_jax.jit(_pure_infer)
    preds = ensure_jax_array(jitted_infer(inputs))
    loss_arr = compute_task_loss(preds, targets, loss_type=loss_type)
    loss_scalar = jax_scalar_to_float(loss_arr)
    acc = compute_classification_accuracy(preds, targets) if loss_type == "cross_entropy" else None
    num_ex = inputs.shape[0]
    return EvalMetrics(
        loss=loss_scalar,
        accuracy=acc,
        num_examples=num_ex,
        step=state.step,
    )


class PaxTrainer:
    """High-level Pax trainer coordinating `SingleTaskConfig`, `PaxGrainDataPipeline`, and `PaxCheckpointManager`.

    Attributes:
        task: Immutable `SingleTaskConfig` binding model, learner, and loss type.
        layer: Instantiated `BasePraxisLayer` kept synchronized with trained parameters.
        learner: `PaxLearner` managing the `zero_optax` gradient transformation and schedule.
        train_pipeline: `PaxGrainDataPipeline` feeding deterministic training batches.
        checkpoint_manager: Optional `PaxCheckpointManager` persisting composite step checkpoints.
    """

    task: SingleTaskConfig
    layer: BasePraxisLayer
    learner: PaxLearner
    train_pipeline: PaxGrainDataPipeline
    checkpoint_manager: PaxCheckpointManager | None

    def __init__(
        self,
        task: SingleTaskConfig,
        train_pipeline: PaxGrainDataPipeline,
        *,
        checkpoint_manager: PaxCheckpointManager | None = None,
    ) -> None:
        """Initialize `PaxTrainer` from `task`, `train_pipeline`, and optional `checkpoint_manager`.

        Args:
            task: `SingleTaskConfig` specifying model, learner, loss, and seed.
            train_pipeline: `PaxGrainDataPipeline` supplying batched training records.
            checkpoint_manager: Optional `PaxCheckpointManager` for Orbax+Grain checkpointing.
        """
        self.task = task
        self.layer = task.instantiate_model()
        self.learner = PaxLearner(task.learner, layer=self.layer)
        self.train_pipeline = train_pipeline
        self.checkpoint_manager = checkpoint_manager

    def init_state(self, sample_inputs: Tensor | JaxArray | None = None) -> TrainState:
        """Initialize a fresh `TrainState` using `zero_jax.random.PRNGKey(self.task.seed)`.

        Args:
            sample_inputs: Optional warmup batch input tensor (if `None`, peeks one batch from `train_pipeline`).

        Returns:
            Validated `TrainState` at `step = 0`.
        """
        if sample_inputs is None:
            peek_iter = self.train_pipeline.create_iterator()
            peek_batch = self.train_pipeline.next_jax_batch(peek_iter)
            warmup_x: Tensor | JaxArray = peek_batch["inputs"]
        else:
            warmup_x = sample_inputs

        prng_key = ensure_jax_array(jax_random.PRNGKey(self.task.seed))
        mdl_vars = extract_jax_params(self.layer, sample_inputs=warmup_x, prng_key=prng_key)
        opt_state = self.learner.init(mdl_vars)
        state = TrainState(step=0, mdl_vars=mdl_vars, opt_states=opt_state)
        state.validate()
        return state

    def restore_or_init(
        self,
        sample_inputs: Tensor | JaxArray | None = None,
    ) -> tuple[TrainState, DataLoaderIterator[ElementTree]]:
        """Restore the latest Orbax+Grain checkpoint if available, otherwise initialize fresh state.

        Args:
            sample_inputs: Optional warmup input tensor for parameter shape discovery.

        Returns:
            Pair `(train_state, data_iterator)` ready to resume or start training.
        """
        template_state = self.init_state(sample_inputs=sample_inputs)
        data_iter = self.train_pipeline.create_iterator()
        if (
            self.checkpoint_manager is not None
            and self.checkpoint_manager.latest_step() is not None
        ):
            restored_state, _, _ = self.checkpoint_manager.restore(
                template_state,
                data_iterator=data_iter,
            )
            bind_jax_params(self.layer, restored_state.mdl_vars)
            return restored_state, data_iter
        return template_state, data_iter

    def train(
        self,
        num_steps: int,
        *,
        state: TrainState | None = None,
        iterator: DataLoaderIterator[ElementTree] | None = None,
    ) -> tuple[TrainState, list[EvalMetrics]]:
        """Run `num_steps` deterministic training steps with automatic Orbax+Grain checkpointing.

        Args:
            num_steps: Strictly positive number of optimization steps to execute (`>= 1`).
            state: Optional starting `TrainState` (calls `restore_or_init()` when `None`).
            iterator: Optional active `DataLoaderIterator` (created or restored when `None`).

        Returns:
            Pair `(final_train_state, history_of_step_metrics)`.
        """
        _ = raise_pax_boundary(
            validate_positive_dim(num_steps, layer_name="PaxTrainer", param_name="num_steps")
        )
        if state is None or iterator is None:
            cur_state, cur_iter = self.restore_or_init()
            if state is not None:
                cur_state = state
            if iterator is not None:
                cur_iter = iterator
        else:
            cur_state = state
            cur_iter = iterator

        history: list[EvalMetrics] = []
        for _ in range(num_steps):
            try:
                batch = self.train_pipeline.next_jax_batch(cur_iter)
            except StopIteration:
                cur_iter = self.train_pipeline.create_iterator()
                batch = self.train_pipeline.next_jax_batch(cur_iter)

            cur_state, step_metrics = train_step(
                self.layer,
                self.learner,
                cur_state,
                batch,
                loss_type=self.task.loss_type,
            )
            history.append(step_metrics)
            if self.checkpoint_manager is not None and self.checkpoint_manager.should_save(
                cur_state.step
            ):
                self.checkpoint_manager.save(
                    cur_state,
                    metadata={"loss_type": self.task.loss_type, "loss": step_metrics.loss},
                    data_iterator=cur_iter,
                    metrics={"loss": step_metrics.loss},
                )

        bind_jax_params(self.layer, cur_state.mdl_vars)
        return cur_state, history

    def evaluate(
        self,
        eval_pipeline: PaxGrainDataPipeline,
        *,
        state: TrainState | None = None,
        max_batches: int | None = None,
    ) -> EvalMetrics:
        """Evaluate `self.layer` across `eval_pipeline` and aggregate weighted `EvalMetrics`.

        Args:
            eval_pipeline: Validation or test `PaxGrainDataPipeline`.
            state: Optional `TrainState` to evaluate (initializes from `self.layer` when `None`).
            max_batches: Optional cap on the number of evaluation batches to consume.

        Returns:
            Dataset-level aggregated `EvalMetrics`.
        """
        active_state = state if state is not None else self.init_state()
        eval_iter = eval_pipeline.create_iterator()
        total_examples = 0
        weighted_loss = 0.0
        weighted_acc = 0.0
        has_acc = False
        batches_seen = 0

        while max_batches is None or batches_seen < max_batches:
            try:
                batch = eval_pipeline.next_jax_batch(eval_iter)
            except StopIteration:
                break
            b_metrics = eval_step(
                self.layer,
                active_state,
                batch,
                loss_type=self.task.loss_type,
            )
            weighted_loss += b_metrics.loss * float(b_metrics.num_examples)
            if b_metrics.accuracy is not None:
                has_acc = True
                weighted_acc += b_metrics.accuracy * float(b_metrics.num_examples)
            total_examples += b_metrics.num_examples
            batches_seen += 1

        denom = float(max(1, total_examples))
        mean_loss = weighted_loss / denom
        mean_acc = (weighted_acc / denom) if has_acc else None
        return EvalMetrics(
            loss=mean_loss,
            accuracy=mean_acc,
            num_examples=total_examples,
            step=active_state.step,
        )


__all__ = [
    "PaxTrainer",
    "eval_step",
    "train_step",
]
