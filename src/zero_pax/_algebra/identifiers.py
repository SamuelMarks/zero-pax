"""Validated NewType domain identifiers, witnesses, and total smart constructors for zero-pax."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Eq,
    Err,
    HashableWitness,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Ord,
    Ordering,
    Result,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_pax._algebra.errors import (
    AxisBoundsDomainFault,
    IrUpstreamDomainFault,
    LayerParameterDomainFault,
    ShapeBroadcastDomainFault,
    ZeroPaxDomainError,
)

CanonicalAxis = NewType("CanonicalAxis", int)
ValidatedShape = NewType("ValidatedShape", tuple[int, ...])
PositiveDim = NewType("PositiveDim", int)
NonNegativeStep = NewType("NonNegativeStep", int)
ProbabilityRate = NewType("ProbabilityRate", float)
LayerScopeName = NewType("LayerScopeName", str)


def _compare_ints(lhs: int, rhs: int) -> Ordering:
    """Compare two integers into an `ml_switcheroo_ir.Ordering` enum member.

    Args:
        lhs: Left integer operand.
        rhs: Right integer operand.

    Returns:
        `Ordering.LT`, `Ordering.EQ`, or `Ordering.GT`.
    """
    if lhs < rhs:
        return Ordering.LT
    if lhs > rhs:
        return Ordering.GT
    return Ordering.EQ


def _compare_floats(lhs: float, rhs: float) -> Ordering:
    """Compare two finite floats into an `ml_switcheroo_ir.Ordering` enum member.

    Args:
        lhs: Left float operand.
        rhs: Right float operand.

    Returns:
        `Ordering.LT`, `Ordering.EQ`, or `Ordering.GT`.
    """
    if lhs < rhs:
        return Ordering.LT
    if lhs > rhs:
        return Ordering.GT
    return Ordering.EQ


def _compare_strs(lhs: str, rhs: str) -> Ordering:
    """Compare two strings lexicographically into an `ml_switcheroo_ir.Ordering` enum member.

    Args:
        lhs: Left string operand.
        rhs: Right string operand.

    Returns:
        `Ordering.LT`, `Ordering.EQ`, or `Ordering.GT`.
    """
    if lhs < rhs:
        return Ordering.LT
    if lhs > rhs:
        return Ordering.GT
    return Ordering.EQ


def _compare_int_tuples(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> Ordering:
    """Compare two integer tuples lexicographically into an `ml_switcheroo_ir.Ordering`.

    Args:
        lhs: Left integer tuple.
        rhs: Right integer tuple.

    Returns:
        `Ordering.LT`, `Ordering.EQ`, or `Ordering.GT`.
    """
    if lhs < rhs:
        return Ordering.LT
    if lhs > rhs:
        return Ordering.GT
    return Ordering.EQ


CANONICAL_AXIS_EQ: Eq[CanonicalAxis] = Eq(eq=lambda a, b: int(a) == int(b))
CANONICAL_AXIS_ORD: Ord[CanonicalAxis] = Ord(
    eq_witness=CANONICAL_AXIS_EQ,
    compare=lambda a, b: _compare_ints(int(a), int(b)),
)
CANONICAL_AXIS_HASH: HashableWitness[CanonicalAxis] = HashableWitness(
    eq_witness=CANONICAL_AXIS_EQ,
    hash_value=hash,
)

VALIDATED_SHAPE_EQ: Eq[ValidatedShape] = Eq(eq=lambda a, b: tuple(a) == tuple(b))
VALIDATED_SHAPE_ORD: Ord[ValidatedShape] = Ord(
    eq_witness=VALIDATED_SHAPE_EQ,
    compare=lambda a, b: _compare_int_tuples(tuple(a), tuple(b)),
)
VALIDATED_SHAPE_HASH: HashableWitness[ValidatedShape] = HashableWitness(
    eq_witness=VALIDATED_SHAPE_EQ,
    hash_value=hash,
)

POSITIVE_DIM_EQ: Eq[PositiveDim] = Eq(eq=lambda a, b: int(a) == int(b))
POSITIVE_DIM_ORD: Ord[PositiveDim] = Ord(
    eq_witness=POSITIVE_DIM_EQ,
    compare=lambda a, b: _compare_ints(int(a), int(b)),
)
POSITIVE_DIM_HASH: HashableWitness[PositiveDim] = HashableWitness(
    eq_witness=POSITIVE_DIM_EQ,
    hash_value=hash,
)

NON_NEGATIVE_STEP_EQ: Eq[NonNegativeStep] = Eq(eq=lambda a, b: int(a) == int(b))
NON_NEGATIVE_STEP_ORD: Ord[NonNegativeStep] = Ord(
    eq_witness=NON_NEGATIVE_STEP_EQ,
    compare=lambda a, b: _compare_ints(int(a), int(b)),
)
NON_NEGATIVE_STEP_HASH: HashableWitness[NonNegativeStep] = HashableWitness(
    eq_witness=NON_NEGATIVE_STEP_EQ,
    hash_value=hash,
)

PROBABILITY_RATE_EQ: Eq[ProbabilityRate] = Eq(eq=lambda a, b: float(a) == float(b))
PROBABILITY_RATE_ORD: Ord[ProbabilityRate] = Ord(
    eq_witness=PROBABILITY_RATE_EQ,
    compare=lambda a, b: _compare_floats(float(a), float(b)),
)
PROBABILITY_RATE_HASH: HashableWitness[ProbabilityRate] = HashableWitness(
    eq_witness=PROBABILITY_RATE_EQ,
    hash_value=hash,
)

LAYER_SCOPE_NAME_EQ: Eq[LayerScopeName] = Eq(eq=lambda a, b: str(a) == str(b))
LAYER_SCOPE_NAME_ORD: Ord[LayerScopeName] = Ord(
    eq_witness=LAYER_SCOPE_NAME_EQ,
    compare=lambda a, b: _compare_strs(str(a), str(b)),
)
LAYER_SCOPE_NAME_HASH: HashableWitness[LayerScopeName] = HashableWitness(
    eq_witness=LAYER_SCOPE_NAME_EQ,
    hash_value=hash,
)


def validate_canonical_axis(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroPaxDomainError, CanonicalAxis]:
    """Validate and canonicalize a signed axis index into `[0, ndim)`, rejecting booleans.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Positive tensor rank.
        operation: Operation label for diagnostic messages.

    Returns:
        `Ok(CanonicalAxis)` when in-bounds, or `Err(AxisBoundsDomainFault)`.
    """
    if not is_non_bool_int(axis) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(
            AxisBoundsDomainFault(
                axis=int(axis),
                ndim=int(ndim),
                operation=operation,
                detail=f"{operation}: axis {axis!r} is invalid for rank {ndim!r}.",
            )
        )
    normalized = axis if axis >= 0 else ndim + axis
    if normalized < 0 or normalized >= ndim:
        return Err(
            AxisBoundsDomainFault(
                axis=axis,
                ndim=ndim,
                operation=operation,
                detail=f"{operation}: axis {axis} is out of bounds for rank {ndim}.",
            )
        )
    return Ok(CanonicalAxis(normalized))


def validate_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroPaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in `dims`, accumulating all errors into `NonEmpty`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic attribution.

    Returns:
        `Valid(ValidatedShape)` when all dimensions are non-boolean non-negative ints, else `Invalid`.
    """
    faults: list[ZeroPaxDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeBroadcastDomainFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"{operation}: dimension[{idx}] must be a non-boolean int, got {dim!r}.",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeBroadcastDomainFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"{operation}: dimension[{idx}] must be >= 0, got {dim}.",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedShape(tuple(cleaned)))


def validate_positive_dim(
    dim: int,
    *,
    layer_name: str = "BasePraxisLayer",
    param_name: str = "dim",
) -> Result[ZeroPaxDomainError, PositiveDim]:
    """Validate a strictly positive feature or batch dimension (`>= 1`), rejecting booleans.

    Args:
        dim: Candidate integer dimension size.
        layer_name: Layer or component name for diagnostic attribution.
        param_name: Parameter name for diagnostic attribution.

    Returns:
        `Ok(PositiveDim)` when `dim >= 1` and non-boolean, else `Err(LayerParameterDomainFault)`.
    """
    if not is_non_bool_int(dim) or dim < 1:
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must be a non-boolean int >= 1, got {dim!r}.",
            )
        )
    return Ok(PositiveDim(dim))


def validate_non_negative_step(
    step: int,
    *,
    layer_name: str = "PaxTrainer",
    param_name: str = "step",
) -> Result[ZeroPaxDomainError, NonNegativeStep]:
    """Validate a non-negative step or epoch counter (`>= 0`), rejecting booleans.

    Args:
        step: Candidate step index.
        layer_name: Component name for diagnostic attribution.
        param_name: Parameter name for diagnostic attribution.

    Returns:
        `Ok(NonNegativeStep)` when `step >= 0` and non-boolean, else `Err(LayerParameterDomainFault)`.
    """
    if not is_non_bool_int(step) or step < 0:
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must be a non-boolean int >= 0, got {step!r}.",
            )
        )
    return Ok(NonNegativeStep(step))


def validate_probability_rate(
    rate: float | int,
    *,
    layer_name: str = "Dropout",
    param_name: str = "keep_prob",
    allow_one: bool = True,
) -> Result[ZeroPaxDomainError, ProbabilityRate]:
    """Validate a probability or dropout rate in `[0.0, 1.0]` (or `[0.0, 1.0)`), rejecting booleans.

    Args:
        rate: Candidate probability scalar.
        layer_name: Layer name for diagnostic attribution.
        param_name: Parameter name for diagnostic attribution.
        allow_one: Whether `1.0` is permitted (`True` for `[0.0, 1.0]`, `False` for `[0.0, 1.0)`).

    Returns:
        `Ok(ProbabilityRate)` when finite and in-bounds, else `Err(LayerParameterDomainFault)`.
    """
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must be a real float, got {rate!r}.",
            )
        )
    frate = float(rate)
    upper_invalid = frate > 1.0 if allow_one else frate >= 1.0
    interval = "[0.0, 1.0]" if allow_one else "[0.0, 1.0)"
    if math.isnan(frate) or frate < 0.0 or upper_invalid:
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must lie in {interval}, got {rate}.",
            )
        )
    return Ok(ProbabilityRate(frate))


def parse_layer_scope_name(raw: str) -> Result[ZeroPaxDomainError, LayerScopeName]:
    """Validate a hierarchical Praxis layer or parameter scope path (`'encoder/layer_0/w'`).

    Args:
        raw: Candidate slash-delimited scope identifier string.

    Returns:
        `Ok(LayerScopeName)` when every slash-separated segment is a valid Python identifier,
        else `Err(IrUpstreamDomainFault)`.
    """
    segments = raw.split("/")
    if not raw or any(not seg or not seg.isidentifier() for seg in segments):
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.SSA_VALUE_NAME,
                    raw_value=raw,
                    reason=f"Layer scope '{raw}' must contain valid slash-separated identifiers.",
                )
            )
        )
    return Ok(LayerScopeName(raw))


__all__ = [
    "CANONICAL_AXIS_EQ",
    "CANONICAL_AXIS_HASH",
    "CANONICAL_AXIS_ORD",
    "LAYER_SCOPE_NAME_EQ",
    "LAYER_SCOPE_NAME_HASH",
    "LAYER_SCOPE_NAME_ORD",
    "NON_NEGATIVE_STEP_EQ",
    "NON_NEGATIVE_STEP_HASH",
    "NON_NEGATIVE_STEP_ORD",
    "POSITIVE_DIM_EQ",
    "POSITIVE_DIM_HASH",
    "POSITIVE_DIM_ORD",
    "PROBABILITY_RATE_EQ",
    "PROBABILITY_RATE_HASH",
    "PROBABILITY_RATE_ORD",
    "VALIDATED_SHAPE_EQ",
    "VALIDATED_SHAPE_HASH",
    "VALIDATED_SHAPE_ORD",
    "CanonicalAxis",
    "LayerScopeName",
    "MeshAxisName",
    "NodeId",
    "NonNegativeStep",
    "OpName",
    "PositiveDim",
    "ProbabilityRate",
    "ValidatedShape",
    "parse_layer_scope_name",
    "validate_canonical_axis",
    "validate_non_negative_step",
    "validate_positive_dim",
    "validate_probability_rate",
    "validate_shape",
]
