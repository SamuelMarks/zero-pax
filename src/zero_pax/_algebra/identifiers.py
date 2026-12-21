"""Validated NewType domain identifiers, witnesses, and total smart constructors for zero-pax."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NewType, TypeAlias

from ml_switcheroo_types import (
    CANONICAL_AXIS_INDEX_EQ,
    CANONICAL_AXIS_INDEX_HASH,
    CANONICAL_AXIS_INDEX_ORD,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    INT_EQ,
    INT_HASH,
    INT_ORD,
    MESH_AXIS_NAME_EQ,
    MESH_AXIS_NAME_HASH,
    MESH_AXIS_NAME_ORD,
    NON_BOOL_INT_EQ,
    NON_BOOL_INT_HASH,
    NON_BOOL_INT_ORD,
    NON_NEGATIVE_FLOAT_EQ,
    NON_NEGATIVE_FLOAT_HASH,
    NON_NEGATIVE_FLOAT_ORD,
    NON_NEGATIVE_INT_EQ,
    NON_NEGATIVE_INT_HASH,
    NON_NEGATIVE_INT_ORD,
    POSITIVE_INT_EQ,
    POSITIVE_INT_HASH,
    POSITIVE_INT_ORD,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    STR_EQ,
    STR_HASH,
    STR_ORD,
    UNIT_INTERVAL_FLOAT_EQ,
    UNIT_INTERVAL_FLOAT_HASH,
    UNIT_INTERVAL_FLOAT_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_MONOID,
    VALIDATED_SHAPE_ORD,
    CanonicalAxisIndex,
    Eq,
    Err,
    HashableWitness,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonBoolInt,
    NonEmpty,
    NonNegativeFloat,
    NonNegativeInt,
    Ok,
    OpName,
    Ord,
    PositiveInt,
    Result,
    SeedU32,
    UnitIntervalFloat,
    Valid,
    ValidatedShape,
    Validation,
    contramap_eq,
    contramap_hash,
    contramap_ord,
    is_non_bool_int,
    parse_canonical_axis,
    parse_mesh_axis_name,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    tuple_eq,
    tuple_hash_witness,
    tuple_ord,
    validate_concrete_shape,
)

from zero_pax._algebra.errors import (
    AxisBoundsDomainFault,
    IrUpstreamDomainFault,
    LayerParameterDomainFault,
    ShapeBroadcastDomainFault,
    ZeroPaxDomainError,
)

AxisName: TypeAlias = MeshAxisName
AXIS_NAME_EQ: Eq[AxisName] = MESH_AXIS_NAME_EQ
AXIS_NAME_ORD: Ord[AxisName] = MESH_AXIS_NAME_ORD
AXIS_NAME_HASH: HashableWitness[AxisName] = MESH_AXIS_NAME_HASH

CanonicalAxis = NewType("CanonicalAxis", int)
PositiveDim = NewType("PositiveDim", int)
NonNegativeStep = NewType("NonNegativeStep", int)
ProbabilityRate = NewType("ProbabilityRate", float)
LayerScopeName = NewType("LayerScopeName", str)

CANONICAL_AXIS_ORD: Ord[CanonicalAxis] = contramap_ord(INT_ORD, int)
CANONICAL_AXIS_EQ: Eq[CanonicalAxis] = CANONICAL_AXIS_ORD.eq_witness
CANONICAL_AXIS_HASH: HashableWitness[CanonicalAxis] = contramap_hash(INT_HASH, int)

POSITIVE_DIM_ORD: Ord[PositiveDim] = contramap_ord(INT_ORD, int)
POSITIVE_DIM_EQ: Eq[PositiveDim] = POSITIVE_DIM_ORD.eq_witness
POSITIVE_DIM_HASH: HashableWitness[PositiveDim] = contramap_hash(INT_HASH, int)

NON_NEGATIVE_STEP_ORD: Ord[NonNegativeStep] = contramap_ord(INT_ORD, int)
NON_NEGATIVE_STEP_EQ: Eq[NonNegativeStep] = NON_NEGATIVE_STEP_ORD.eq_witness
NON_NEGATIVE_STEP_HASH: HashableWitness[NonNegativeStep] = contramap_hash(INT_HASH, int)

PROBABILITY_RATE_ORD: Ord[ProbabilityRate] = contramap_ord(FLOAT_ORD, float)
PROBABILITY_RATE_EQ: Eq[ProbabilityRate] = PROBABILITY_RATE_ORD.eq_witness
PROBABILITY_RATE_HASH: HashableWitness[ProbabilityRate] = contramap_hash(FLOAT_HASH, float)

LAYER_SCOPE_NAME_ORD: Ord[LayerScopeName] = contramap_ord(STR_ORD, str)
LAYER_SCOPE_NAME_EQ: Eq[LayerScopeName] = LAYER_SCOPE_NAME_ORD.eq_witness
LAYER_SCOPE_NAME_HASH: HashableWitness[LayerScopeName] = contramap_hash(STR_HASH, str)


def validate_canonical_axis(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroPaxDomainError, CanonicalAxis]:
    """Validate and canonicalize a signed axis index into `[0, ndim)`, rejecting booleans.

    Delegates bounds canonicalization to Tier-0 `ml_switcheroo_types.parse_canonical_axis`.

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
    parsed = parse_canonical_axis(axis, ndim)
    if isinstance(parsed, Err):
        return Err(
            AxisBoundsDomainFault(
                axis=axis,
                ndim=ndim,
                operation=operation,
                detail=f"{operation}: axis {axis} is out of bounds for rank {ndim}.",
            )
        )
    return Ok(CanonicalAxis(int(parsed.value)))


def validate_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroPaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in `dims`, accumulating all errors into `NonEmpty`.

    Produces a Tier-0 `ml_switcheroo_types.ValidatedShape` tuple of `NonNegativeInt` dimensions.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic attribution.

    Returns:
        `Valid(ValidatedShape)` when all dimensions are non-boolean non-negative ints, else `Invalid`.
    """
    faults: list[ZeroPaxDomainError] = []
    cleaned: list[NonNegativeInt] = []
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
        else:
            parsed_dim = parse_non_negative_int(dim)
            if isinstance(parsed_dim, Err):
                faults.append(
                    ShapeBroadcastDomainFault(
                        lhs_shape=raw_tuple,
                        rhs_shape=(),
                        operation=operation,
                        detail=f"{operation}: dimension[{idx}] must be >= 0, got {dim}.",
                    )
                )
            else:
                cleaned.append(parsed_dim.value)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedShape(tuple(cleaned)))


def validate_positive_dim(
    dim: int,
    *,
    layer_name: str = "BasePraxisLayer",
    param_name: str = "dim",
) -> Result[ZeroPaxDomainError, PositiveDim]:
    """Validate a strictly positive feature or batch dimension (`>= 1`) via Tier-0 `parse_positive_int`.

    Args:
        dim: Candidate integer dimension size.
        layer_name: Layer or component name for diagnostic attribution.
        param_name: Parameter name for diagnostic attribution.

    Returns:
        `Ok(PositiveDim)` when `dim >= 1` and non-boolean, else `Err(LayerParameterDomainFault)`.
    """
    parsed = parse_positive_int(dim)
    if isinstance(parsed, Err):
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must be a non-boolean int >= 1, got {dim!r}.",
            )
        )
    return Ok(PositiveDim(int(parsed.value)))


def validate_non_negative_step(
    step: int,
    *,
    layer_name: str = "PaxTrainer",
    param_name: str = "step",
) -> Result[ZeroPaxDomainError, NonNegativeStep]:
    """Validate a non-negative step or epoch counter (`>= 0`) via Tier-0 `parse_non_negative_int`.

    Args:
        step: Candidate step index.
        layer_name: Component name for diagnostic attribution.
        param_name: Parameter name for diagnostic attribution.

    Returns:
        `Ok(NonNegativeStep)` when `step >= 0` and non-boolean, else `Err(LayerParameterDomainFault)`.
    """
    parsed = parse_non_negative_int(step)
    if isinstance(parsed, Err):
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must be a non-boolean int >= 0, got {step!r}.",
            )
        )
    return Ok(NonNegativeStep(int(parsed.value)))


def validate_probability_rate(
    rate: float | int,
    *,
    layer_name: str = "Dropout",
    param_name: str = "keep_prob",
    allow_one: bool = True,
) -> Result[ZeroPaxDomainError, ProbabilityRate]:
    """Validate a probability or dropout rate in `[0.0, 1.0]` (or `[0.0, 1.0)`) via Tier-0 `parse_unit_interval_float`.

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
    interval = "[0.0, 1.0]" if allow_one else "[0.0, 1.0)"
    parsed = parse_unit_interval_float(frate)
    if isinstance(parsed, Err) or math.isnan(frate) or (not allow_one and frate >= 1.0):
        return Err(
            LayerParameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                constraint=f"{layer_name}.{param_name} must lie in {interval}, got {rate}.",
            )
        )
    return Ok(ProbabilityRate(float(parsed.value)))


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
    "AXIS_NAME_EQ",
    "AXIS_NAME_HASH",
    "AXIS_NAME_ORD",
    "AxisName",
    "CANONICAL_AXIS_EQ",
    "CANONICAL_AXIS_HASH",
    "CANONICAL_AXIS_INDEX_EQ",
    "CANONICAL_AXIS_INDEX_HASH",
    "CANONICAL_AXIS_INDEX_ORD",
    "CANONICAL_AXIS_ORD",
    "CanonicalAxis",
    "CanonicalAxisIndex",
    "FLOAT_EQ",
    "FLOAT_HASH",
    "FLOAT_ORD",
    "INT_EQ",
    "INT_HASH",
    "INT_ORD",
    "LAYER_SCOPE_NAME_EQ",
    "LAYER_SCOPE_NAME_HASH",
    "LAYER_SCOPE_NAME_ORD",
    "LayerScopeName",
    "MESH_AXIS_NAME_EQ",
    "MESH_AXIS_NAME_HASH",
    "MESH_AXIS_NAME_ORD",
    "MeshAxisName",
    "NON_BOOL_INT_EQ",
    "NON_BOOL_INT_HASH",
    "NON_BOOL_INT_ORD",
    "NON_NEGATIVE_FLOAT_EQ",
    "NON_NEGATIVE_FLOAT_HASH",
    "NON_NEGATIVE_FLOAT_ORD",
    "NON_NEGATIVE_INT_EQ",
    "NON_NEGATIVE_INT_HASH",
    "NON_NEGATIVE_INT_ORD",
    "NON_NEGATIVE_STEP_EQ",
    "NON_NEGATIVE_STEP_HASH",
    "NON_NEGATIVE_STEP_ORD",
    "NodeId",
    "NonBoolInt",
    "NonNegativeFloat",
    "NonNegativeInt",
    "NonNegativeStep",
    "OpName",
    "POSITIVE_DIM_EQ",
    "POSITIVE_DIM_HASH",
    "POSITIVE_DIM_ORD",
    "POSITIVE_INT_EQ",
    "POSITIVE_INT_HASH",
    "POSITIVE_INT_ORD",
    "PROBABILITY_RATE_EQ",
    "PROBABILITY_RATE_HASH",
    "PROBABILITY_RATE_ORD",
    "PositiveDim",
    "PositiveInt",
    "ProbabilityRate",
    "SEED_U32_EQ",
    "SEED_U32_HASH",
    "SEED_U32_ORD",
    "STR_EQ",
    "STR_HASH",
    "STR_ORD",
    "SeedU32",
    "UNIT_INTERVAL_FLOAT_EQ",
    "UNIT_INTERVAL_FLOAT_HASH",
    "UNIT_INTERVAL_FLOAT_ORD",
    "UnitIntervalFloat",
    "VALIDATED_SHAPE_EQ",
    "VALIDATED_SHAPE_HASH",
    "VALIDATED_SHAPE_MONOID",
    "VALIDATED_SHAPE_ORD",
    "ValidatedShape",
    "contramap_eq",
    "contramap_hash",
    "contramap_ord",
    "parse_canonical_axis",
    "parse_layer_scope_name",
    "parse_mesh_axis_name",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_positive_int",
    "parse_seed_u32",
    "parse_unit_interval_float",
    "tuple_eq",
    "tuple_hash_witness",
    "tuple_ord",
    "validate_canonical_axis",
    "validate_concrete_shape",
    "validate_non_negative_step",
    "validate_positive_dim",
    "validate_probability_rate",
    "validate_shape",
]
