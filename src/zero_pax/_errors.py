"""Closed algebraic ZeroPaxDomainError sum type, catamorphisms, and boundary exception hierarchy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_ir import (
    Eq,
    Err,
    Invalid,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    format_ir_domain_error,
)

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream `ml-switcheroo-ir` domain failure embedded into `ZeroPaxDomainError`.

    Attributes:
        error: Closed `IrDomainError` variant from `ml-switcheroo-ir`.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream `ml-switcheroo-compiler` domain failure embedded into `ZeroPaxDomainError`.

    Attributes:
        error: Closed `CompilerDomainError` variant from `ml-switcheroo-compiler`.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class DTypeResolutionDomainFault:
    """Unsupported or malformed data-type specification fault variant.

    Attributes:
        raw_dtype: Unrecognized data-type token string.
        detail: Human-readable diagnostic message.
    """

    raw_dtype: str
    detail: str


@dataclass(frozen=True, slots=True)
class ShapeBroadcastDomainFault:
    """Incompatible tensor shape, reshape, or contraction dimension fault variant.

    Attributes:
        lhs_shape: Left or source tensor shape tuple.
        rhs_shape: Right or target tensor shape tuple.
        operation: Operation identifier where shape unification failed.
        detail: Human-readable diagnostic message.
    """

    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]
    operation: str
    detail: str


@dataclass(frozen=True, slots=True)
class AxisBoundsDomainFault:
    """Out-of-bounds or boolean axis index fault variant.

    Attributes:
        axis: Offending signed axis integer.
        ndim: Tensor rank against which `axis` was validated.
        operation: Operation label for diagnostic attribution.
        detail: Human-readable diagnostic message.
    """

    axis: int
    ndim: int
    operation: str
    detail: str


@dataclass(frozen=True, slots=True)
class IndexSpecDomainFault:
    """Out-of-bounds or unsized 0D indexing/iteration fault variant.

    Attributes:
        index_repr: String representation of the offending index or slice.
        shape: Shape of the indexed tensor.
        detail: Human-readable diagnostic message.
        is_index_error: Whether boundary projection raises `ZeroPaxIndexError` (`IndexError`).
        is_type_error: Whether boundary projection raises `ZeroPaxTypeError` (`TypeError`).
    """

    index_repr: str
    shape: tuple[int, ...]
    detail: str
    is_index_error: bool = False
    is_type_error: bool = False


@dataclass(frozen=True, slots=True)
class EinsumEquationDomainFault:
    """Invalid Einstein summation subscript syntax or operand arity/dimension fault variant.

    Attributes:
        equation: Einstein summation equation string.
        operand_shapes: Tuple of operand tensor shapes supplied to `einsum`.
        detail: Human-readable diagnostic message.
    """

    equation: str
    operand_shapes: tuple[tuple[int, ...], ...]
    detail: str


@dataclass(frozen=True, slots=True)
class ConfigInstantiationDomainFault:
    """Invalid `PaxConfig` or template instantiation fault variant.

    Attributes:
        config_desc: Representation of the invalid configuration container.
        detail: Human-readable diagnostic message.
    """

    config_desc: str
    detail: str


@dataclass(frozen=True, slots=True)
class LayerParameterDomainFault:
    """Invalid layer hyperparameter, missing parameter key, or probability bound fault variant.

    Attributes:
        layer_name: Layer or subsystem identifier.
        param_name: Parameter or hyperparameter name.
        constraint: Human-readable diagnostic message describing the violated invariant.
        is_key_error: Whether boundary projection raises `ZeroPaxKeyError` (`KeyError`).
    """

    layer_name: str
    param_name: str
    constraint: str
    is_key_error: bool = False


@dataclass(frozen=True, slots=True)
class CheckpointLifecycleDomainFault:
    """Orbax/Pax checkpoint save, restore, or export lifecycle fault variant.

    Attributes:
        directory: Target checkpoint or export directory path string.
        step: Optional training step associated with the operation.
        detail: Human-readable diagnostic message.
    """

    directory: str
    step: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class PipelineInputDomainFault:
    """Grain/Pax input pipeline batching, sharding, or schema fault variant.

    Attributes:
        stage: Pipeline stage or loader identifier.
        detail: Human-readable diagnostic message.
    """

    stage: str
    detail: str


@dataclass(frozen=True, slots=True)
class BatchZeroPaxFault:
    """Non-empty batch of accumulated `ZeroPaxDomainError` values from applicative `Validation`.

    Attributes:
        errors: Non-empty collection of accumulated domain faults.
    """

    errors: NonEmpty[ZeroPaxDomainError]


ZeroPaxDomainError: TypeAlias = (
    IrUpstreamDomainFault
    | CompilerUpstreamDomainFault
    | DTypeResolutionDomainFault
    | ShapeBroadcastDomainFault
    | AxisBoundsDomainFault
    | IndexSpecDomainFault
    | EinsumEquationDomainFault
    | ConfigInstantiationDomainFault
    | LayerParameterDomainFault
    | CheckpointLifecycleDomainFault
    | PipelineInputDomainFault
    | BatchZeroPaxFault
)


def fold_zero_pax_error(
    err: ZeroPaxDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_dtype: Callable[[DTypeResolutionDomainFault], _R],
    on_shape: Callable[[ShapeBroadcastDomainFault], _R],
    on_axis: Callable[[AxisBoundsDomainFault], _R],
    on_index: Callable[[IndexSpecDomainFault], _R],
    on_einsum: Callable[[EinsumEquationDomainFault], _R],
    on_config: Callable[[ConfigInstantiationDomainFault], _R],
    on_layer_param: Callable[[LayerParameterDomainFault], _R],
    on_checkpoint: Callable[[CheckpointLifecycleDomainFault], _R],
    on_pipeline: Callable[[PipelineInputDomainFault], _R],
    on_batch: Callable[[BatchZeroPaxFault], _R],
) -> _R:
    """Exhaustively fold (catamorphism) a `ZeroPaxDomainError` sum value into `_R`.

    Args:
        err: Closed `ZeroPaxDomainError` variant to eliminate.
        on_ir: Eliminator for `IrUpstreamDomainFault`.
        on_compiler: Eliminator for `CompilerUpstreamDomainFault`.
        on_dtype: Eliminator for `DTypeResolutionDomainFault`.
        on_shape: Eliminator for `ShapeBroadcastDomainFault`.
        on_axis: Eliminator for `AxisBoundsDomainFault`.
        on_index: Eliminator for `IndexSpecDomainFault`.
        on_einsum: Eliminator for `EinsumEquationDomainFault`.
        on_config: Eliminator for `ConfigInstantiationDomainFault`.
        on_layer_param: Eliminator for `LayerParameterDomainFault`.
        on_checkpoint: Eliminator for `CheckpointLifecycleDomainFault`.
        on_pipeline: Eliminator for `PipelineInputDomainFault`.
        on_batch: Eliminator for `BatchZeroPaxFault`.

    Returns:
        Result of applying the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, DTypeResolutionDomainFault):
        return on_dtype(err)
    if isinstance(err, ShapeBroadcastDomainFault):
        return on_shape(err)
    if isinstance(err, AxisBoundsDomainFault):
        return on_axis(err)
    if isinstance(err, IndexSpecDomainFault):
        return on_index(err)
    if isinstance(err, EinsumEquationDomainFault):
        return on_einsum(err)
    if isinstance(err, ConfigInstantiationDomainFault):
        return on_config(err)
    if isinstance(err, LayerParameterDomainFault):
        return on_layer_param(err)
    if isinstance(err, CheckpointLifecycleDomainFault):
        return on_checkpoint(err)
    if isinstance(err, PipelineInputDomainFault):
        return on_pipeline(err)
    return on_batch(err)


def format_zero_pax_error(err: ZeroPaxDomainError) -> str:
    """Render a `ZeroPaxDomainError` deterministically into a human-readable diagnostic string.

    Args:
        err: Domain error value to format.

    Returns:
        Formatted diagnostic message string.
    """
    return fold_zero_pax_error(
        err,
        on_ir=lambda f: format_ir_domain_error(f.error),
        on_compiler=lambda f: format_compiler_domain_error(f.error),
        on_dtype=lambda f: f.detail,
        on_shape=lambda f: f.detail,
        on_axis=lambda f: f.detail,
        on_index=lambda f: f.detail,
        on_einsum=lambda f: f.detail,
        on_config=lambda f: f.detail,
        on_layer_param=lambda f: f.constraint,
        on_checkpoint=lambda f: f.detail,
        on_pipeline=lambda f: f.detail,
        on_batch=lambda f: "; ".join(format_zero_pax_error(item) for item in f.errors),
    )


ZERO_PAX_ERROR_EQ: Eq[ZeroPaxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_PAX_ERROR_PRETTY: Pretty[ZeroPaxDomainError] = Pretty(render=format_zero_pax_error)


class ZeroPaxError(Exception):
    """Unified root boundary exception carrying a pure algebraic `ZeroPaxDomainError` payload.

    Attributes:
        fault: Closed `ZeroPaxDomainError` variant that triggered this boundary exception.
    """

    fault: ZeroPaxDomainError

    def __init__(self, fault: ZeroPaxDomainError, message: str) -> None:
        """Initialize `ZeroPaxError` with its algebraic `fault` and formatted `message`.

        Args:
            fault: Closed `ZeroPaxDomainError` variant.
            message: Human-readable exception message.
        """
        self.fault = fault
        super().__init__(message)


class ZeroPaxValueError(ZeroPaxError, ValueError):
    """Boundary exception inheriting from `ZeroPaxError` and standard `ValueError`."""


class ZeroPaxTypeError(ZeroPaxError, TypeError):
    """Boundary exception inheriting from `ZeroPaxError` and standard `TypeError`."""


class ZeroPaxKeyError(ZeroPaxError, KeyError):
    """Boundary exception inheriting from `ZeroPaxError` and standard `KeyError`."""


class ZeroPaxIndexError(ZeroPaxError, IndexError):
    """Boundary exception inheriting from `ZeroPaxError` and standard `IndexError`."""


class ZeroPaxRuntimeError(ZeroPaxError, RuntimeError):
    """Boundary exception inheriting from `ZeroPaxError` and standard `RuntimeError`."""


def _project_index_fault(fault: IndexSpecDomainFault, msg: str) -> ZeroPaxError:
    """Project an `IndexSpecDomainFault` to `ZeroPaxIndexError`, `ZeroPaxTypeError`, or `ZeroPaxValueError`.

    Args:
        fault: Pure `IndexSpecDomainFault` value.
        msg: Rendered diagnostic string.

    Returns:
        Matching `ZeroPaxError` subclass instance.
    """
    if fault.is_index_error:
        return ZeroPaxIndexError(fault, msg)
    if fault.is_type_error:
        return ZeroPaxTypeError(fault, msg)
    return ZeroPaxValueError(fault, msg)


def _project_batch_fault(fault: BatchZeroPaxFault, msg: str) -> ZeroPaxError:
    """Project a `BatchZeroPaxFault` preserving the primary exception category of its head fault.

    Args:
        fault: Non-empty batch fault value.
        msg: Rendered batch diagnostic string.

    Returns:
        Matching `ZeroPaxError` subclass instance.
    """
    head_exc = to_pax_exception(fault.errors.head)
    if isinstance(head_exc, TypeError):
        return ZeroPaxTypeError(fault, msg)
    if isinstance(head_exc, IndexError):
        return ZeroPaxIndexError(fault, msg)
    if isinstance(head_exc, KeyError):
        return ZeroPaxKeyError(fault, msg)
    if isinstance(head_exc, RuntimeError):
        return ZeroPaxRuntimeError(fault, msg)
    return ZeroPaxValueError(fault, msg)


def to_pax_exception(err: ZeroPaxDomainError) -> ZeroPaxError:
    """Project a pure `ZeroPaxDomainError` onto its upstream-compatible `ZeroPaxError` subclass.

    Args:
        err: Pure algebraic domain error value.

    Returns:
        Concrete `ZeroPaxError` subclass instance (`ValueError`, `TypeError`, `KeyError`,
        `IndexError`, or `RuntimeError`).
    """
    msg = format_zero_pax_error(err)
    return fold_zero_pax_error(
        err,
        on_ir=lambda f: ZeroPaxValueError(f, msg),
        on_compiler=lambda f: ZeroPaxValueError(f, msg),
        on_dtype=lambda f: ZeroPaxValueError(f, msg),
        on_shape=lambda f: ZeroPaxValueError(f, msg),
        on_axis=lambda f: ZeroPaxValueError(f, msg),
        on_index=lambda f: _project_index_fault(f, msg),
        on_einsum=lambda f: ZeroPaxValueError(f, msg),
        on_config=lambda f: ZeroPaxValueError(f, msg),
        on_layer_param=lambda f: (
            ZeroPaxKeyError(f, msg) if f.is_key_error else ZeroPaxValueError(f, msg)
        ),
        on_checkpoint=lambda f: ZeroPaxRuntimeError(f, msg),
        on_pipeline=lambda f: ZeroPaxValueError(f, msg),
        on_batch=lambda f: _project_batch_fault(f, msg),
    )


def raise_pax_domain_error(err: ZeroPaxDomainError) -> NoReturn:
    """Raise the boundary `ZeroPaxError` exception projected from `err`.

    Args:
        err: Pure `ZeroPaxDomainError` value to project and raise.

    Returns:
        Never returns; always raises a `ZeroPaxError`.

    Raises:
        ZeroPaxError: Upstream-compatible `ZeroPaxError` subclass.
    """
    raise to_pax_exception(err)


def raise_pax_boundary(res: Result[ZeroPaxDomainError, _T]) -> _T:
    """Unwrap an `Ok` result at a public API boundary or raise the projected `ZeroPaxError`.

    Args:
        res: Total `Result[ZeroPaxDomainError, _T]` computation outcome.

    Returns:
        Unwrapped `_T` value when `res` is `Ok`.

    Raises:
        ZeroPaxError: Projected boundary exception when `res` is `Err`.
    """
    if isinstance(res, Err):
        raise to_pax_exception(res.error)
    return res.value


def raise_pax_validation_boundary(
    val: Validation[NonEmpty[ZeroPaxDomainError], _T],
) -> _T:
    """Unwrap a `Valid` outcome at a public API boundary or raise a projected `ZeroPaxError`.

    Args:
        val: Applicative `Validation[NonEmpty[ZeroPaxDomainError], _T]` outcome.

    Returns:
        Unwrapped `_T` value when `val` is `Valid`.

    Raises:
        ZeroPaxError: Projected boundary exception for single or accumulated `NonEmpty` faults.
    """
    if isinstance(val, Invalid):
        if len(val.errors.tail) == 0:
            raise to_pax_exception(val.errors.head)
        raise to_pax_exception(BatchZeroPaxFault(errors=val.errors))
    return val.value


__all__ = [
    "ZERO_PAX_ERROR_EQ",
    "ZERO_PAX_ERROR_PRETTY",
    "AxisBoundsDomainFault",
    "BatchZeroPaxFault",
    "CheckpointLifecycleDomainFault",
    "CompilerUpstreamDomainFault",
    "ConfigInstantiationDomainFault",
    "DTypeResolutionDomainFault",
    "EinsumEquationDomainFault",
    "IndexSpecDomainFault",
    "IrUpstreamDomainFault",
    "LayerParameterDomainFault",
    "PipelineInputDomainFault",
    "ShapeBroadcastDomainFault",
    "ZeroPaxDomainError",
    "ZeroPaxError",
    "ZeroPaxIndexError",
    "ZeroPaxKeyError",
    "ZeroPaxRuntimeError",
    "ZeroPaxTypeError",
    "ZeroPaxValueError",
    "fold_zero_pax_error",
    "format_zero_pax_error",
    "raise_pax_boundary",
    "raise_pax_domain_error",
    "raise_pax_validation_boundary",
    "to_pax_exception",
]
