"""Atomic Pax checkpoint management and serving export backed by zero-orbax and zero-grain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import zero_grain
from zero_grain import DataLoaderIterator
from zero_grain._types import ElementTree
from zero_jax import numpy as jnp
from zero_jax.numpy import ndarray as JaxArray
from zero_orbax import checkpoint as ocp
from zero_orbax import export as oexp
from zero_orbax.types import JsonValue as OrbaxJsonValue
from zero_orbax.types import PyTree as OrbaxPyTree

from zero_pax._errors import CheckpointLifecycleDomainFault, raise_pax_domain_error
from zero_pax.paxml.train_states import TrainState
from zero_pax.praxis.base import BasePraxisLayer
from zero_pax.praxis.trees import ensure_jax_array, praxis_to_jax_callable
from zero_pax.types import Tensor

PaxMetadataScalar: TypeAlias = str | int | float | bool
PaxMetadataDict: TypeAlias = dict[str, PaxMetadataScalar]


@dataclass(frozen=True, slots=True)
class PaxCheckpointConfig:
    """Configuration record governing `PaxCheckpointManager` persistence and retention.

    Attributes:
        directory: Filesystem directory root storing step checkpoint subdirectories.
        save_interval_steps: Step cadence between automatic saves (`>= 1`).
        max_to_keep: Optional maximum number of retained checkpoints.
        best_mode: Whether metric ranking maximizes (`'max'`) or minimizes (`'min'`) target metrics.
    """

    directory: str
    save_interval_steps: int = 1
    max_to_keep: int | None = 3
    best_mode: Literal["min", "max"] = "min"


class PaxCheckpointManager:
    """Atomic multi-item Pax checkpoint manager over `zero_orbax.checkpoint` and `zero_grain`.

    Atomically persists and restores `TrainState` (model parameters + Optax optimizer state),
    JSON experiment metadata, and optional `zero_grain.DataLoaderIterator` cursor states inside
    a single `zero_orbax.checkpoint.CheckpointManager` composite step directory.

    Attributes:
        config: Immutable `PaxCheckpointConfig`.
        manager: Underlying `zero_orbax.checkpoint.CheckpointManager`.
    """

    config: PaxCheckpointConfig
    manager: ocp.CheckpointManager

    def __init__(
        self,
        config: PaxCheckpointConfig,
        *,
        include_data_iterator: bool = True,
    ) -> None:
        """Initialize `PaxCheckpointManager` with `zero_orbax` composite item handlers.

        Args:
            config: `PaxCheckpointConfig` specifying directory, cadence, and retention.
            include_data_iterator: Whether to register a `'data_iter'` `PyGrainCheckpointHandler` slot.
        """
        if not config.directory.strip():
            raise_pax_domain_error(
                CheckpointLifecycleDomainFault(
                    directory=config.directory,
                    step=None,
                    detail="PaxCheckpointConfig.directory must be a non-empty path string.",
                )
            )
        self.config = config
        self._include_data_iterator = include_data_iterator
        zero_grain.register_with_orbax()

        handlers: dict[str, ocp.CheckpointHandler] = {
            "state": ocp.PyTreeCheckpointHandler(),
            "metadata": ocp.JsonCheckpointHandler(),
        }
        if include_data_iterator:
            handlers["data_iter"] = ocp.PyGrainCheckpointHandler()

        options = ocp.CheckpointManagerOptions(
            save_interval_steps=config.save_interval_steps,
            max_to_keep=config.max_to_keep,
            best_mode=config.best_mode,
            create=True,
            enable_async_checkpointing=False,
        )
        self.manager = ocp.CheckpointManager(
            directory=config.directory,
            options=options,
            item_handlers=handlers,
        )

    def should_save(self, step: int) -> bool:
        """Return whether `self.manager` is scheduled to save a checkpoint at `step`.

        Args:
            step: Candidate training step number.

        Returns:
            `True` when `step` satisfies the configured save cadence.
        """
        return self.manager.should_save(step)

    def latest_step(self) -> int | None:
        """Return the most recently persisted step number, or `None` if empty.

        Returns:
            Latest checkpoint step integer or `None`.
        """
        return self.manager.latest_step()

    def best_step(self) -> int | None:
        """Return the checkpoint step with the best recorded metric value, or `None`.

        Returns:
            Best checkpoint step integer or `None`.
        """
        return self.manager.best_step()

    def all_steps(self) -> tuple[int, ...]:
        """Return all persisted checkpoint step numbers in ascending order.

        Returns:
            Sorted tuple of saved step integers.
        """
        return tuple(sorted(int(s) for s in self.manager.all_steps()))

    def save(
        self,
        train_state: TrainState,
        *,
        metadata: Mapping[str, PaxMetadataScalar] | None = None,
        data_iterator: DataLoaderIterator[ElementTree] | None = None,
        metrics: Mapping[str, float] | None = None,
        force: bool = False,
    ) -> bool:
        """Atomically save `train_state`, `metadata`, and optional `data_iterator` at `train_state.step`.

        Args:
            train_state: Validated `TrainState` to persist.
            metadata: Optional JSON-serializable metadata dictionary.
            data_iterator: Optional `zero_grain.DataLoaderIterator` when `include_data_iterator` is enabled.
            metrics: Optional scalar metrics dictionary for best-checkpoint retention.
            force: Whether to bypass `save_interval_steps` cadence checks.

        Returns:
            `True` if a checkpoint was written at `train_state.step`, `False` if skipped.
        """
        train_state.validate()
        meta_payload: dict[str, OrbaxJsonValue] = {
            "step": int(train_state.step),
        }
        if metadata is not None:
            for k, v in metadata.items():
                meta_payload[str(k)] = v

        composite_kwargs: dict[str, ocp.args.CheckpointArgs] = {
            "state": ocp.args.PyTreeSave(train_state.to_orbax_state_dict()),
            "metadata": ocp.args.JsonSave(meta_payload),
        }
        if self._include_data_iterator and data_iterator is not None:
            composite_kwargs["data_iter"] = zero_grain.PyGrainCheckpointSave(data_iterator)

        saved = self.manager.save(
            step=train_state.step,
            args=ocp.args.Composite(**composite_kwargs),
            metrics=metrics,
            force=force,
        )
        self.manager.wait_until_finished()
        return saved

    def restore(
        self,
        template_state: TrainState,
        *,
        step: int | None = None,
        data_iterator: DataLoaderIterator[ElementTree] | None = None,
    ) -> tuple[TrainState, PaxMetadataDict, DataLoaderIterator[ElementTree] | None]:
        """Restore `(TrainState, metadata, data_iterator)` from `step` (or latest step if `None`).

        Args:
            template_state: Reference `TrainState` providing `mdl_vars` shapes/dtypes and `OptState` tree.
            step: Specific checkpoint step to restore (`None` selects `self.latest_step()`).
            data_iterator: Optional target `DataLoaderIterator` whose cursor will be restored in-place.

        Returns:
            Triple `(restored_train_state, restored_metadata, restored_data_iterator)`.
        """
        target_step = step if step is not None else self.latest_step()
        if target_step is None:
            raise_pax_domain_error(
                CheckpointLifecycleDomainFault(
                    directory=self.config.directory,
                    step=None,
                    detail=f"No checkpoints found in {self.config.directory!r} to restore.",
                )
            )

        restore_kwargs: dict[str, ocp.args.CheckpointArgs] = {
            "state": ocp.args.PyTreeRestore(),
            "metadata": ocp.args.JsonRestore(),
        }
        if self._include_data_iterator and data_iterator is not None:
            restore_kwargs["data_iter"] = zero_grain.PyGrainCheckpointRestore(data_iterator)

        restored_bundle = self.manager.restore(
            step=target_step,
            args=ocp.args.Composite(**restore_kwargs),
        )
        bundle_map: Mapping[str, OrbaxPyTree] = (
            restored_bundle if isinstance(restored_bundle, Mapping) else {}
        )
        raw_state = bundle_map.get("state")
        state_map: Mapping[str, OrbaxPyTree] = raw_state if isinstance(raw_state, Mapping) else {}
        restored_state = TrainState.from_orbax_state_dict(state_map, template_state)

        raw_meta = bundle_map.get("metadata")
        meta_map: Mapping[str, OrbaxPyTree] = raw_meta if isinstance(raw_meta, Mapping) else {}
        clean_meta: PaxMetadataDict = {
            str(k): (v if isinstance(v, (str, int, float, bool)) else str(v))
            for k, v in meta_map.items()
        }

        restored_iter: DataLoaderIterator[ElementTree] | None = data_iterator
        return restored_state, clean_meta, restored_iter

    def close(self) -> None:
        """Wait for any pending operations and close the underlying `CheckpointManager`."""
        self.manager.wait_until_finished()
        self.manager.close()


def export_pax_model(
    layer: BasePraxisLayer,
    params: Mapping[str, JaxArray],
    export_dir: str | Path,
    *,
    signature_key: str = "serving_default",
) -> oexp.ExportManager:
    """Wrap a trained `BasePraxisLayer` and `params` in `zero_orbax.export.JaxModule` and save to disk.

    Args:
        layer: Trained Praxis layer defining the forward inference architecture.
        params: Trained parameter dictionary (`dict[str, JaxArray]`).
        export_dir: Destination directory path where the exported Orbax artifact is written.
        signature_key: Serving signature key bound on the `ExportManager`.

    Returns:
        Configured `zero_orbax.export.ExportManager` whose artifact has been persisted to `export_dir`.
    """
    forward_fn = praxis_to_jax_callable(layer)
    params_payload: dict[str, OrbaxPyTree] = {
        str(k): Tensor.from_jax(v).tolist() for k, v in sorted(params.items())
    }
    param_shapes: dict[str, tuple[int, ...]] = {str(k): v.shape for k, v in params.items()}
    param_dtypes: dict[str, str] = {str(k): str(v.dtype) for k, v in params.items()}

    def _orbax_apply(raw_params: OrbaxPyTree, raw_inputs: OrbaxPyTree) -> OrbaxPyTree:
        """Execute `forward_fn` over Orbax-provided `raw_params` and `raw_inputs` PyTrees.

        Args:
            raw_params: Stored model parameters from `JaxModule`.
            raw_inputs: Serving input tensor or nested list.

        Returns:
            Inference output `JaxArray` (or nested list).
        """
        params_map: Mapping[str, OrbaxPyTree] = (
            raw_params if isinstance(raw_params, Mapping) else {}
        )
        jax_params: dict[str, JaxArray] = {}
        for k, v in params_map.items():
            ks = str(k)
            arr = (
                v
                if isinstance(v, JaxArray)
                else ensure_jax_array(jnp.asarray(v, dtype=param_dtypes[ks]))
            )
            if arr.shape != param_shapes[ks]:
                arr = arr.reshape(param_shapes[ks])
            jax_params[ks] = arr
        in_arr = (
            raw_inputs
            if isinstance(raw_inputs, JaxArray)
            else ensure_jax_array(jnp.asarray(raw_inputs))
        )
        out_arr = forward_fn(jax_params, in_arr)
        return Tensor.from_jax(out_arr).tolist()

    jax_module = oexp.JaxModule(
        params=params_payload,
        apply_fn=_orbax_apply,
        trainable=False,
    )
    serving_cfg = oexp.ServingConfig(signature_key=signature_key)
    export_mgr = oexp.ExportManager(module=jax_module, serving_configs=(serving_cfg,))
    export_mgr.save(str(export_dir))
    return export_mgr


__all__ = [
    "PaxCheckpointConfig",
    "PaxCheckpointManager",
    "PaxMetadataDict",
    "PaxMetadataScalar",
    "export_pax_model",
]
