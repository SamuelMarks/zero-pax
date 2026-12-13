"""Deterministic Pax data input pipelines backed by zero-grain DataLoader, MapDataset, and Samplers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import zero_grain
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from zero_grain import (
    Batch,
    BatchDataset,
    DataLoader,
    DataLoaderIterator,
    FilterTransform,
    IndexSampler,
    InMemoryDataSource,
    MapDataset,
    MapTransform,
    NoSharding,
    SequentialSampler,
    ShardOptions,
)
from zero_grain._types import ElementTree
from zero_jax import numpy as jnp
from zero_jax.numpy import ndarray as JaxArray

from zero_pax._errors import PipelineInputDomainFault, raise_pax_domain_error
from zero_pax._tensor_core import NestedSequence, asarray
from zero_pax.praxis.trees import ensure_jax_array
from zero_pax.types import Tensor

PaxRecordDict = dict[str, NestedSequence]


class _CallableMapTransform(MapTransform[ElementTree, ElementTree]):
    """Concrete `zero_grain.MapTransform` wrapping a pure record mapping callable."""

    def __init__(self, fn: Callable[[ElementTree], ElementTree]) -> None:
        """Initialize `_CallableMapTransform` with `fn`.

        Args:
            fn: Pure element transformation function.
        """
        super().__init__()
        self._fn = fn

    def map(self, element: ElementTree) -> ElementTree:
        """Apply `self._fn` to `element`.

        Args:
            element: Input dataset element tree.

        Returns:
            Transformed dataset element tree.
        """
        return self._fn(element)


class _CallableFilterTransform(FilterTransform[ElementTree]):
    """Concrete `zero_grain.FilterTransform` wrapping a pure boolean record predicate."""

    def __init__(self, predicate: Callable[[ElementTree], bool]) -> None:
        """Initialize `_CallableFilterTransform` with `predicate`.

        Args:
            predicate: Boolean predicate returning `True` for kept records.
        """
        super().__init__()
        self._predicate = predicate

    def filter(self, element: ElementTree) -> bool:
        """Return whether `element` satisfies `self._predicate`.

        Args:
            element: Candidate dataset element tree.

        Returns:
            `True` to keep `element`, `False` to filter it out.
        """
        return self._predicate(element)


@dataclass(frozen=True, slots=True)
class PaxGrainInputConfig:
    """Configuration record for deterministic `PaxGrainDataPipeline` execution.

    Attributes:
        batch_size: Positive mini-batch size (`>= 1`).
        shuffle: Whether to deterministically shuffle each epoch using `zero_grain.IndexSampler`.
        seed: Integer PRNG seed for `IndexSampler` and `MapDataset.seed`.
        num_epochs: Optional number of epochs (`None` for single epoch).
        drop_remainder: Whether to drop trailing incomplete batches or shards.
        shard_index: Current host/worker shard rank in `[0, shard_count)`.
        shard_count: Total number of data-parallel shards (`>= 1`).
    """

    batch_size: int = 4
    shuffle: bool = True
    seed: int = 42
    num_epochs: int | None = 1
    drop_remainder: bool = False
    shard_index: int = 0
    shard_count: int = 1


def _element_tree_to_jax_batch(batch_elem: ElementTree) -> dict[str, JaxArray]:
    """Convert a collated `zero_grain` batch dictionary into `dict[str, JaxArray]`.

    Args:
        batch_elem: Collated batch returned by `zero_grain.DataLoaderIterator`.

    Returns:
        Dictionary mapping feature/target keys (`'inputs'`, `'targets'`) to `JaxArray` values.
    """
    if not isinstance(batch_elem, Mapping):
        raise_pax_domain_error(
            PipelineInputDomainFault(
                stage="PaxGrainDataPipeline.collate",
                detail=f"Expected batched mapping record from zero_grain, got {type(batch_elem)!r}.",
            )
        )
    out: dict[str, JaxArray] = {}
    for key, val in batch_elem.items():
        if isinstance(val, JaxArray):
            out[str(key)] = val
        elif isinstance(val, (int, float, bool)):
            out[str(key)] = ensure_jax_array(jnp.asarray(val))
        elif isinstance(val, (list, tuple)):
            pax_t = Tensor.from_jax(ensure_jax_array(jnp.asarray(val)))
            out[str(key)] = pax_t.to_jax()
        elif isinstance(val, CompilerTensor):
            out[str(key)] = JaxArray(val)
        else:
            out[str(key)] = ensure_jax_array(jnp.asarray(0.0))
    return out


class PaxGrainDataPipeline:
    """Deterministic, shardable, and Orbax-checkpointable Pax input pipeline over `zero-grain`.

    Attributes:
        config: Immutable `PaxGrainInputConfig` controlling batching, shuffling, and sharding.
        data_source: Backing `zero_grain.InMemoryDataSource` over input records.
        data_loader: Configured `zero_grain.DataLoader` instance.
    """

    config: PaxGrainInputConfig
    data_source: InMemoryDataSource[ElementTree]
    data_loader: DataLoader[ElementTree]

    def __init__(
        self,
        records: Sequence[Mapping[str, NestedSequence]],
        config: PaxGrainInputConfig | None = None,
        *,
        map_fn: Callable[[ElementTree], ElementTree] | None = None,
        filter_fn: Callable[[ElementTree], bool] | None = None,
    ) -> None:
        """Initialize `PaxGrainDataPipeline` from in-memory `records` and `config`.

        Args:
            records: Non-empty sequence of feature dictionaries (e.g. `{'inputs': ..., 'targets': ...}`).
            config: Optional `PaxGrainInputConfig` (defaults to `PaxGrainInputConfig()`).
            map_fn: Optional pure element preprocessing function wrapped as a `zero_grain.MapTransform`.
            filter_fn: Optional pure element predicate wrapped as a `zero_grain.FilterTransform`.
        """
        if not records:
            raise_pax_domain_error(
                PipelineInputDomainFault(
                    stage="PaxGrainDataPipeline.__init__",
                    detail="PaxGrainDataPipeline requires at least one record.",
                )
            )
        self.config = config if config is not None else PaxGrainInputConfig()
        if self.config.batch_size < 1:
            raise_pax_domain_error(
                PipelineInputDomainFault(
                    stage="PaxGrainDataPipeline.__init__",
                    detail=f"batch_size must be >= 1, got {self.config.batch_size}.",
                )
            )

        normalized_records: list[ElementTree] = [
            _nested_mapping_to_element_tree(rec) for rec in records
        ]
        self._records = normalized_records
        self.data_source = InMemoryDataSource(elements=normalized_records)

        shard_opts: ShardOptions = (
            NoSharding()
            if self.config.shard_count == 1 and self.config.shard_index == 0
            else ShardOptions(
                shard_index=self.config.shard_index,
                shard_count=self.config.shard_count,
                drop_remainder=self.config.drop_remainder,
            )
        )
        sampler: zero_grain.Sampler = (
            IndexSampler(
                num_records=len(normalized_records),
                shard_options=shard_opts,
                shuffle=True,
                num_epochs=self.config.num_epochs,
                seed=self.config.seed,
            )
            if self.config.shuffle
            else SequentialSampler(
                num_records=len(normalized_records),
                shard_options=shard_opts,
                num_epochs=self.config.num_epochs,
            )
        )

        ops: list[
            MapTransform[ElementTree, ElementTree]
            | FilterTransform[ElementTree]
            | Batch[ElementTree, ElementTree]
        ] = []
        if filter_fn is not None:
            ops.append(_CallableFilterTransform(filter_fn))
        if map_fn is not None:
            ops.append(_CallableMapTransform(map_fn))
        ops.append(
            Batch(
                batch_size=self.config.batch_size,
                drop_remainder=self.config.drop_remainder,
                as_jax_array=True,
            )
        )

        self.data_loader = DataLoader(
            data_source=self.data_source,
            sampler=sampler,
            operations=ops,
            worker_count=0,
            shard_options=shard_opts,
        )

    def create_iterator(self) -> DataLoaderIterator[ElementTree]:
        """Create a fresh, stateful `zero_grain.DataLoaderIterator` ready for iteration & checkpointing.

        Returns:
            `DataLoaderIterator` supporting `get_state()`, `set_state()`, and Orbax persistence.
        """
        return iter(self.data_loader)

    def next_jax_batch(
        self,
        iterator: DataLoaderIterator[ElementTree],
    ) -> dict[str, JaxArray]:
        """Fetch the next batch from `iterator` as a `dict[str, JaxArray]`.

        Args:
            iterator: Active `DataLoaderIterator` produced by `create_iterator()`.

        Returns:
            Dictionary mapping batch keys to `JaxArray` tensors.
        """
        raw_batch = next(iterator)
        return _element_tree_to_jax_batch(raw_batch)

    def next_pax_batch(
        self,
        iterator: DataLoaderIterator[ElementTree],
    ) -> dict[str, Tensor]:
        """Fetch the next batch from `iterator` as a `dict[str, zero_pax.Tensor]`.

        Args:
            iterator: Active `DataLoaderIterator` produced by `create_iterator()`.

        Returns:
            Dictionary mapping batch keys to `zero_pax.Tensor` instances.
        """
        jax_batch = self.next_jax_batch(iterator)
        return {k: Tensor.from_jax(v) for k, v in jax_batch.items()}

    def as_map_dataset(self) -> BatchDataset[ElementTree]:
        """Construct an equivalent functional `zero_grain.MapDataset` pipeline over `self.data_source`.

        Returns:
            Batched `zero_grain.BatchDataset` supporting random-access batch indexing.
        """
        ds: MapDataset[ElementTree] = MapDataset.source(self._records)
        if self.config.shuffle:
            ds = ds.seed(self.config.seed).shuffle()
        if self.config.num_epochs is not None and self.config.num_epochs > 1:
            ds = ds.repeat(self.config.num_epochs)
        return ds.batch(
            batch_size=self.config.batch_size,
            drop_remainder=self.config.drop_remainder,
        )


def _nested_to_element_tree(val: NestedSequence) -> ElementTree:
    """Convert a `zero_pax` `NestedSequence` into a `zero_grain` `JaxArray` or scalar `ElementTree` leaf.

    Converting multi-element sequences into `JaxArray` leaves ensures `zero_grain.Batch`
    stacks examples along leading batch axis `0` (`[B, ...]`) rather than transposing Python
    list PyTree containers.

    Args:
        val: Scalar or nested sequence of scalars.

    Returns:
        `ElementTree` scalar or `JaxArray` leaf.
    """
    if isinstance(val, (int, float, bool)):
        return val
    return asarray(val).to_jax()


def _nested_mapping_to_element_tree(record: Mapping[str, NestedSequence]) -> ElementTree:
    """Convert a string-keyed mapping of `NestedSequence` values into a `zero_grain` `ElementTree`.

    Args:
        record: Mapping from field names to scalars or nested scalar sequences.

    Returns:
        Dictionary of `ElementTree` values.
    """
    return {str(k): _nested_to_element_tree(v) for k, v in record.items()}


__all__ = [
    "PaxGrainDataPipeline",
    "PaxGrainInputConfig",
    "PaxRecordDict",
]
