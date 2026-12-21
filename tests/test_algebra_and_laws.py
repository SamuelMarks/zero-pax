"""Exhaustive tests for the Haskell-inspired algebraic typing spine, dialect laws, codecs, and graph proofs."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_ir import (
    DType as IrDType,
)
from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    LogicalGraph,
    LogicalMesh,
    LogicalNode,
    NonEmpty,
    Ok,
    Ordering,
    PartitionSpec,
    TensorSpec,
    Valid,
)
from zero_jax import Device as JaxDevice
from zero_jax import random as jax_random
from zero_jax.numpy import ndarray as JaxArray

from zero_pax import _tensor_core, _tensor_ops
from zero_pax._algebra import (
    BASE_PARAMETER_EQ,
    BASE_PARAMETER_PRETTY,
    BASE_PARAMETER_PYTREE_TYPECLASS,
    CANONICAL_AXIS_EQ,
    CANONICAL_AXIS_HASH,
    CANONICAL_AXIS_ORD,
    COMPILER_TENSOR_VALUE_EQ,
    DIAGNOSTIC_TUPLE_MONOID,
    FLOAT_SUM_MONOID,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    LAYER_ENDOMORPHISM_MONOID,
    LAYER_SCOPE_NAME_EQ,
    LAYER_SCOPE_NAME_HASH,
    LAYER_SCOPE_NAME_ORD,
    NON_NEGATIVE_STEP_EQ,
    NON_NEGATIVE_STEP_HASH,
    NON_NEGATIVE_STEP_ORD,
    PARAMETER_ARCHIVE_CODEC,
    PARAMETER_ARCHIVE_JSON_CODEC,
    PAX_TENSOR_PRETTY,
    POSITIVE_DIM_EQ,
    POSITIVE_DIM_HASH,
    POSITIVE_DIM_ORD,
    PROBABILITY_RATE_EQ,
    PROBABILITY_RATE_HASH,
    PROBABILITY_RATE_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_ORD,
    ZERO_PAX_DEVICE_CODEC,
    ZERO_PAX_DEVICE_EQ,
    ZERO_PAX_DTYPE_CODEC,
    ZERO_PAX_DTYPE_STR_EQ,
    ZERO_PAX_ERROR_EQ,
    ZERO_PAX_ERROR_PRETTY,
    ZERO_PAX_JAX_ARRAY_EQ,
    ZERO_PAX_JAX_ARRAY_ISO,
    ZERO_PAX_RNG_WITNESS,
    ZERO_PAX_TENSOR_EQ,
    ZERO_PAX_TENSOR_ISO,
    AxisBoundsDomainFault,
    BatchZeroPaxFault,
    CheckpointLifecycleDomainFault,
    CompilerUpstreamDomainFault,
    ConfigInstantiationDomainFault,
    DTypeResolutionDomainFault,
    EinsumEquationDomainFault,
    IndexSpecDomainFault,
    IrUpstreamDomainFault,
    LayerParameterDomainFault,
    PipelineInputDomainFault,
    PurePaxLayerModule,
    ShapeBroadcastDomainFault,
    ZeroPaxDomainError,
    ZeroPaxError,
    ZeroPaxIndexError,
    ZeroPaxKeyError,
    ZeroPaxRuntimeError,
    ZeroPaxTypeError,
    ZeroPaxValueError,
    build_default_pax_dialect_samples,
    compile_verified_pax_graph,
    ensure_pax_pytree_registrations,
    fold_zero_pax_error,
    format_zero_pax_error,
    freeze_pax_graph,
    functionalize_pax_module,
    jax_array_to_compiler_tensor,
    optimize_proven_pax_graph,
    params_to_frozen_archive,
    parse_layer_scope_name,
    prove_pax_graph_acyclic,
    pytree_fold_map,
    pytree_leaves_all,
    pytree_leaves_any,
    pytree_leaves_sum,
    raise_pax_boundary,
    raise_pax_domain_error,
    raise_pax_validation_boundary,
    to_pax_exception,
    upgrade_pax_graph_schema,
    upgrade_pax_graph_sharding,
    validate_canonical_axis,
    validate_non_negative_step,
    validate_positive_dim,
    validate_probability_rate,
    validate_shape,
    verify_zero_pax_dialect_contract,
)
from zero_pax._algebra.witnesses import (
    _flatten_base_parameter_compiler,
    _unflatten_base_parameter_compiler,
)
from zero_pax.praxis.layers import (
    BertModel,
    Identity,
    RandomVectorQuantizer,
    StackingOverTime,
)
from zero_pax.praxis.trees import ensure_jax_array
from zero_pax.types import BaseParameter, Tensor, WeightInit


def test_closed_error_sum_type_and_boundary_eliminators() -> None:
    """Verify all 12 `ZeroPaxDomainError` variants, `fold_zero_pax_error`, and boundary exceptions."""
    ir_fault = IrUpstreamDomainFault(
        IdentifierParseError(
            kind=IdentifierKind.NODE_ID,
            raw_value="0bad",
            reason="invalid identifier",
        )
    )
    comp_fault = CompilerUpstreamDomainFault(
        InvariantViolationFault(
            subsystem="pax",
            invariant="inv",
            context="ctx",
        )
    )
    dtype_fault = DTypeResolutionDomainFault(raw_dtype="bad_dt", detail="bad dtype")
    shape_fault = ShapeBroadcastDomainFault(
        lhs_shape=(2,),
        rhs_shape=(3,),
        operation="add",
        detail="shape mismatch",
    )
    axis_fault = AxisBoundsDomainFault(axis=4, ndim=2, operation="sum", detail="axis oob")
    idx_oob = IndexSpecDomainFault(
        index_repr="5", shape=(2,), detail="idx oob", is_index_error=True
    )
    idx_type = IndexSpecDomainFault(index_repr="len", shape=(), detail="0d len", is_type_error=True)
    idx_val = IndexSpecDomainFault(index_repr="::0", shape=(2,), detail="bad slice")
    einsum_fault = EinsumEquationDomainFault(
        equation="ij->k", operand_shapes=((2, 2),), detail="bad einsum"
    )
    cfg_fault = ConfigInstantiationDomainFault(config_desc="PaxConfig()", detail="cls is None")
    param_val_fault = LayerParameterDomainFault(
        layer_name="Linear",
        param_name="dim",
        constraint="dim >= 1",
    )
    param_key_fault = LayerParameterDomainFault(
        layer_name="Linear",
        param_name="missing_w",
        constraint="missing key",
        is_key_error=True,
    )
    ckpt_fault = CheckpointLifecycleDomainFault(
        directory="/tmp/ckpt", step=None, detail="no checkpoint"
    )
    pipe_fault = PipelineInputDomainFault(stage="batch", detail="empty dataset")

    batch_type = BatchZeroPaxFault(errors=NonEmpty(head=idx_type, tail=(dtype_fault,)))
    batch_idx = BatchZeroPaxFault(errors=NonEmpty(head=idx_oob, tail=(axis_fault,)))
    batch_key = BatchZeroPaxFault(errors=NonEmpty(head=param_key_fault, tail=()))
    batch_rt = BatchZeroPaxFault(errors=NonEmpty(head=ckpt_fault, tail=()))
    batch_val = BatchZeroPaxFault(errors=NonEmpty(head=shape_fault, tail=(pipe_fault,)))

    all_faults: tuple[ZeroPaxDomainError, ...] = (
        ir_fault,
        comp_fault,
        dtype_fault,
        shape_fault,
        axis_fault,
        idx_oob,
        idx_type,
        idx_val,
        einsum_fault,
        cfg_fault,
        param_val_fault,
        param_key_fault,
        ckpt_fault,
        pipe_fault,
        batch_type,
        batch_idx,
        batch_key,
        batch_rt,
        batch_val,
    )

    for item in all_faults:
        assert ZERO_PAX_ERROR_EQ.eq(item, item)
        rendered = ZERO_PAX_ERROR_PRETTY.render(item)
        assert rendered == format_zero_pax_error(item) and len(rendered) > 0
        exc = to_pax_exception(item)
        assert isinstance(exc, ZeroPaxError)
        assert exc.fault == item

    assert isinstance(to_pax_exception(idx_oob), ZeroPaxIndexError)
    assert isinstance(to_pax_exception(idx_type), ZeroPaxTypeError)
    assert isinstance(to_pax_exception(idx_val), ZeroPaxValueError)
    assert isinstance(to_pax_exception(param_key_fault), ZeroPaxKeyError)
    assert isinstance(to_pax_exception(param_val_fault), ZeroPaxValueError)
    assert isinstance(to_pax_exception(ckpt_fault), ZeroPaxRuntimeError)
    assert isinstance(to_pax_exception(batch_type), ZeroPaxTypeError)
    assert isinstance(to_pax_exception(batch_idx), ZeroPaxIndexError)
    assert isinstance(to_pax_exception(batch_key), ZeroPaxKeyError)
    assert isinstance(to_pax_exception(batch_rt), ZeroPaxRuntimeError)
    assert isinstance(to_pax_exception(batch_val), ZeroPaxValueError)

    tag = fold_zero_pax_error(
        axis_fault,
        on_ir=lambda _: "ir",
        on_compiler=lambda _: "comp",
        on_dtype=lambda _: "dtype",
        on_shape=lambda _: "shape",
        on_axis=lambda _: "axis",
        on_index=lambda _: "index",
        on_einsum=lambda _: "einsum",
        on_config=lambda _: "cfg",
        on_layer_param=lambda _: "param",
        on_checkpoint=lambda _: "ckpt",
        on_pipeline=lambda _: "pipe",
        on_batch=lambda _: "batch",
    )
    assert tag == "axis"

    ok_res: Ok[int] = Ok(42)
    assert raise_pax_boundary(ok_res) == 42
    err_res: Err[ZeroPaxDomainError] = Err(idx_oob)
    with pytest.raises(ZeroPaxIndexError):
        raise_pax_boundary(err_res)

    valid_res: Valid[str] = Valid("clean")
    assert raise_pax_validation_boundary(valid_res) == "clean"
    invalid_single: Invalid[NonEmpty[ZeroPaxDomainError]] = Invalid(
        NonEmpty(head=param_key_fault, tail=())
    )
    with pytest.raises(ZeroPaxKeyError):
        raise_pax_validation_boundary(invalid_single)
    invalid_multi: Invalid[NonEmpty[ZeroPaxDomainError]] = Invalid(
        NonEmpty(head=ckpt_fault, tail=(pipe_fault,))
    )
    with pytest.raises(ZeroPaxRuntimeError):
        raise_pax_validation_boundary(invalid_multi)

    with pytest.raises(ZeroPaxValueError):
        raise_pax_domain_error(dtype_fault)


def test_refined_newtype_identifiers_and_orderings() -> None:
    """Verify all 6 refined `NewType` smart constructors and `Eq`/`Ord`/`HashableWitness` laws."""
    ax0_res = validate_canonical_axis(0, 3)
    ax2_res = validate_canonical_axis(-1, 3)
    assert isinstance(ax0_res, Ok) and isinstance(ax2_res, Ok)
    ax0, ax2 = ax0_res.value, ax2_res.value
    assert CANONICAL_AXIS_EQ.eq(ax0, ax0)
    assert not CANONICAL_AXIS_EQ.eq(ax0, ax2)
    assert CANONICAL_AXIS_ORD.compare(ax0, ax2) == Ordering.LT
    assert CANONICAL_AXIS_ORD.compare(ax2, ax0) == Ordering.GT
    assert CANONICAL_AXIS_ORD.compare(ax0, ax0) == Ordering.EQ
    assert isinstance(CANONICAL_AXIS_HASH.hash_value(ax0), int)
    assert isinstance(validate_canonical_axis(True, 3), Err)
    assert isinstance(validate_canonical_axis(0, 0), Err)
    assert isinstance(validate_canonical_axis(3, 3), Err)
    assert isinstance(validate_canonical_axis(-4, 3), Err)

    sh1_val = validate_shape((2, 0, 3))
    sh2_val = validate_shape((2, 4, 3))
    assert isinstance(sh1_val, Valid) and isinstance(sh2_val, Valid)
    sh1, sh2 = sh1_val.value, sh2_val.value
    assert VALIDATED_SHAPE_EQ.eq(sh1, sh1)
    assert VALIDATED_SHAPE_ORD.compare(sh1, sh2) == Ordering.LT
    assert VALIDATED_SHAPE_ORD.compare(sh2, sh1) == Ordering.GT
    assert VALIDATED_SHAPE_ORD.compare(sh1, sh1) == Ordering.EQ
    assert isinstance(VALIDATED_SHAPE_HASH.hash_value(sh1), int)
    sh_bad = validate_shape((2, True, -3))
    assert isinstance(sh_bad, Invalid) and len(sh_bad.errors.tail) == 1

    pd1_res = validate_positive_dim(2)
    pd2_res = validate_positive_dim(8)
    assert isinstance(pd1_res, Ok) and isinstance(pd2_res, Ok)
    pd1, pd2 = pd1_res.value, pd2_res.value
    assert POSITIVE_DIM_EQ.eq(pd1, pd1)
    assert POSITIVE_DIM_ORD.compare(pd1, pd2) == Ordering.LT
    assert POSITIVE_DIM_ORD.compare(pd2, pd1) == Ordering.GT
    assert POSITIVE_DIM_ORD.compare(pd1, pd1) == Ordering.EQ
    assert isinstance(POSITIVE_DIM_HASH.hash_value(pd1), int)
    assert isinstance(validate_positive_dim(0), Err)
    assert isinstance(validate_positive_dim(True), Err)

    st0_res = validate_non_negative_step(0)
    st5_res = validate_non_negative_step(5)
    assert isinstance(st0_res, Ok) and isinstance(st5_res, Ok)
    st0, st5 = st0_res.value, st5_res.value
    assert NON_NEGATIVE_STEP_EQ.eq(st0, st0)
    assert NON_NEGATIVE_STEP_ORD.compare(st0, st5) == Ordering.LT
    assert NON_NEGATIVE_STEP_ORD.compare(st5, st0) == Ordering.GT
    assert NON_NEGATIVE_STEP_ORD.compare(st5, st5) == Ordering.EQ
    assert isinstance(NON_NEGATIVE_STEP_HASH.hash_value(st5), int)
    assert isinstance(validate_non_negative_step(-1), Err)
    assert isinstance(validate_non_negative_step(False), Err)

    pr_low_res = validate_probability_rate(0.25)
    pr_high_res = validate_probability_rate(1.0, allow_one=True)
    assert isinstance(pr_low_res, Ok) and isinstance(pr_high_res, Ok)
    pr_low, pr_high = pr_low_res.value, pr_high_res.value
    assert PROBABILITY_RATE_EQ.eq(pr_low, pr_low)
    assert PROBABILITY_RATE_ORD.compare(pr_low, pr_high) == Ordering.LT
    assert PROBABILITY_RATE_ORD.compare(pr_high, pr_low) == Ordering.GT
    assert PROBABILITY_RATE_ORD.compare(pr_low, pr_low) == Ordering.EQ
    assert isinstance(PROBABILITY_RATE_HASH.hash_value(pr_low), int)
    assert isinstance(validate_probability_rate(1.0, allow_one=False), Err)
    assert isinstance(validate_probability_rate(-0.1), Err)
    assert isinstance(validate_probability_rate(1.2), Err)
    assert isinstance(validate_probability_rate(float("nan")), Err)
    assert isinstance(validate_probability_rate(True), Err)

    sc_a_res = parse_layer_scope_name("encoder/layer_0/w")
    sc_b_res = parse_layer_scope_name("encoder/layer_1/w")
    assert isinstance(sc_a_res, Ok) and isinstance(sc_b_res, Ok)
    sc_a, sc_b = sc_a_res.value, sc_b_res.value
    assert LAYER_SCOPE_NAME_EQ.eq(sc_a, sc_a)
    assert LAYER_SCOPE_NAME_ORD.compare(sc_a, sc_b) == Ordering.LT
    assert LAYER_SCOPE_NAME_ORD.compare(sc_b, sc_a) == Ordering.GT
    assert LAYER_SCOPE_NAME_ORD.compare(sc_a, sc_a) == Ordering.EQ
    assert isinstance(LAYER_SCOPE_NAME_HASH.hash_value(sc_a), int)
    assert isinstance(parse_layer_scope_name(""), Err)
    assert isinstance(parse_layer_scope_name("encoder//w"), Err)
    assert isinstance(parse_layer_scope_name("encoder/0bad"), Err)


def test_dialect_contract_laws_and_error_branches() -> None:
    """Verify `verify_zero_pax_dialect_contract()` and all `Iso`, `Codec`, `RNG`, and module branches."""
    law_result = verify_zero_pax_dialect_contract()
    assert isinstance(law_result, Valid)

    pax_t = _tensor_ops.array([[1.0, -2.0], [3.0, 4.0]], dtype="float32")
    jax_res = ZERO_PAX_JAX_ARRAY_ISO.to_target(pax_t)
    assert isinstance(jax_res, Ok)
    back_res = ZERO_PAX_JAX_ARRAY_ISO.from_target(jax_res.value)
    assert isinstance(back_res, Ok) and ZERO_PAX_TENSOR_EQ.eq(pax_t, back_res.value)
    assert ZERO_PAX_JAX_ARRAY_EQ.eq(jax_res.value, jax_res.value)
    assert COMPILER_TENSOR_VALUE_EQ.eq(pax_t.to_compiler_tensor(), pax_t.to_compiler_tensor())
    assert ZERO_PAX_DTYPE_STR_EQ.eq("float32", "float32")
    assert ZERO_PAX_DEVICE_EQ.eq(JaxDevice("cpu", 0), JaxDevice("cpu", 0))

    # Unsupported complex64 dtype branches across tensor_iso, dtype_codec, and jax_array_to_compiler_tensor
    bad_pax_t = Tensor([1.0], (1,), dtype=IrDType.complex64)
    assert isinstance(ZERO_PAX_TENSOR_ISO.to_target(bad_pax_t), Err)
    bad_comp_t = compiler_array([1.0], dtype=CompilerDType.complex64)
    assert isinstance(ZERO_PAX_TENSOR_ISO.from_target(bad_comp_t), Err)
    assert isinstance(ZERO_PAX_DTYPE_CODEC.decode(CompilerDType.complex64), Err)
    assert ZERO_PAX_DTYPE_CODEC.encode("DType.float64") == CompilerDType.float64
    assert ZERO_PAX_DTYPE_CODEC.encode("unknown_fallback") == CompilerDType.float32
    fallback_comp = jax_array_to_compiler_tensor(JaxArray(bad_comp_t))
    assert fallback_comp.shape == (1,)

    # Device codec error branch for negative ordinal
    from ml_switcheroo_types import DeviceType

    neg_dev = CompilerDevice.model_construct(device_type=DeviceType.CPU, index=-1)
    assert isinstance(ZERO_PAX_DEVICE_CODEC.decode(neg_dev), Err)

    # RNG witness error branches
    bad_key = JaxArray(compiler_array([1, 2, 3], dtype=CompilerDType.int32))
    good_key = ensure_jax_array(jax_random.PRNGKey(9))
    assert isinstance(ZERO_PAX_RNG_WITNESS.split_key(good_key, 0), Err)
    assert isinstance(ZERO_PAX_RNG_WITNESS.split_key(bad_key, 2), Err)
    assert isinstance(ZERO_PAX_RNG_WITNESS.to_canonical_seed(bad_key), Err)
    assert isinstance(
        ZERO_PAX_RNG_WITNESS.from_canonical_seed(
            compiler_array([1, 2, 3], dtype=CompilerDType.int32)
        ),
        Err,
    )

    # Functionalize module and sample forward error branches
    samples = build_default_pax_dialect_samples()
    raw_first = samples.sample_modules[0]
    assert isinstance(raw_first, PurePaxLayerModule)
    sample_mod: PurePaxLayerModule = raw_first
    fn_res = functionalize_pax_module(sample_mod)
    assert isinstance(fn_res, Ok)
    fn_mod = fn_res.value
    non_mapping_tree = compiler_array([1.0], dtype=CompilerDType.float32)
    assert isinstance(fn_mod.reconstruct(non_mapping_tree, sample_mod.buffers), Err)
    assert isinstance(fn_mod.reconstruct(sample_mod.params, non_mapping_tree), Err)
    nested_bad_leaf: dict[str, dict[str, CompilerDevice]] = {}
    assert isinstance(
        fn_mod.reconstruct({"bad": {"inner": non_mapping_tree}}, sample_mod.buffers), Err
    )
    assert len(nested_bad_leaf) == 0
    assert isinstance(fn_mod.pure_forward(non_mapping_tree, sample_mod.buffers, ()), Err)
    assert isinstance(fn_mod.pure_forward(sample_mod.params, sample_mod.buffers, ()), Err)


def test_witnesses_monoids_pytrees_codecs_and_proven_graphs() -> None:
    """Verify `LAYER_ENDOMORPHISM_MONOID`, `BaseParameter` PyTree, `PARAMETER_ARCHIVE_CODEC`, and `ProvenGraph`."""
    t_in = _tensor_ops.array([1.0, 2.0, 3.0], dtype="float32")
    assert PAX_TENSOR_PRETTY.render(t_in) == repr(t_in)
    assert DIAGNOSTIC_TUPLE_MONOID.mconcat([("a",), ("b", "c")]) == ("a", "b", "c")
    assert FLOAT_SUM_MONOID.mconcat([1.5, 2.5, -1.0]) == 3.0

    # Layer endomorphism monoid identity and associativity laws
    id_fn = LAYER_ENDOMORPHISM_MONOID.empty()
    assert ZERO_PAX_TENSOR_EQ.eq(id_fn(t_in), t_in)

    def _f_add(x: Tensor) -> Tensor:
        """Add `2.0` to `x`.

        Args:
            x: Input `Tensor`.

        Returns:
            Shifted `Tensor`.
        """
        return x + 2.0

    def _f_mul(x: Tensor) -> Tensor:
        """Multiply `x` by `3.0`.

        Args:
            x: Input `Tensor`.

        Returns:
            Scaled `Tensor`.
        """
        return x * 3.0

    def _f_sub(x: Tensor) -> Tensor:
        """Subtract `1.0` from `x`.

        Args:
            x: Input `Tensor`.

        Returns:
            Shifted `Tensor`.
        """
        return x - 1.0

    lhs_fn = LAYER_ENDOMORPHISM_MONOID.combine(
        LAYER_ENDOMORPHISM_MONOID.combine(_f_add, _f_mul), _f_sub
    )
    rhs_fn = LAYER_ENDOMORPHISM_MONOID.combine(
        _f_add, LAYER_ENDOMORPHISM_MONOID.combine(_f_mul, _f_sub)
    )
    assert ZERO_PAX_TENSOR_EQ.eq(lhs_fn(t_in), rhs_fn(t_in))
    assert ZERO_PAX_TENSOR_EQ.eq(lhs_fn(t_in), _tensor_ops.array([8.0, 11.0, 14.0]))

    # BaseParameter PyTree witnesses (compiler and zero_jax TupleMappableDataclassProtocol)
    p1 = BaseParameter(_tensor_ops.array([2.0, 4.0], dtype="float32"))
    p2 = BaseParameter(_tensor_ops.array([2.0, 4.0], dtype="float32"))
    assert BASE_PARAMETER_EQ.eq(p1, p2)
    assert "BaseParameter" in BASE_PARAMETER_PRETTY.render(p1)
    reg = ensure_pax_pytree_registrations()
    assert (
        reg.node_type is BaseParameter
        and BASE_PARAMETER_PYTREE_TYPECLASS.node_type is BaseParameter
    )
    children, aux = _flatten_base_parameter_compiler(p1)
    rebuilt = _unflatten_base_parameter_compiler(aux, children)
    assert BASE_PARAMETER_EQ.eq(p1, rebuilt)
    rebuilt_default_aux = _unflatten_base_parameter_compiler(None, children)
    assert BASE_PARAMETER_EQ.eq(p1, rebuilt_default_aux)

    tup = p1.to_tuple()
    from_jax_tup = BaseParameter.from_tuple(tup)
    assert isinstance(from_jax_tup, BaseParameter) and BASE_PARAMETER_EQ.eq(p1, from_jax_tup)
    from_empty = BaseParameter.from_tuple(((), ("value",)))
    assert isinstance(from_empty, BaseParameter) and float(from_empty()) == 0.0
    from_scalar = BaseParameter.from_tuple(((7.0,), ("value",)))
    assert isinstance(from_scalar, BaseParameter) and float(from_scalar()) == 7.0
    from_nested = BaseParameter.from_tuple((([1.0],), ("value",)))
    assert isinstance(from_nested, BaseParameter) and float(from_nested()) == 0.0

    # Parameter archive codecs and FrozenTensorArchive
    params_map = {
        "linear/w": _tensor_ops.array([[1.0, -0.5], [0.25, 2.0]], dtype="float32"),
        "linear/b": _tensor_ops.array([3, -1], dtype="int32"),
    }
    wire_bytes = PARAMETER_ARCHIVE_CODEC.encode(params_map)
    dec_res = PARAMETER_ARCHIVE_CODEC.decode(wire_bytes)
    assert isinstance(dec_res, Ok)
    assert ZERO_PAX_TENSOR_EQ.eq(dec_res.value["linear/w"], params_map["linear/w"])
    assert ZERO_PAX_TENSOR_EQ.eq(dec_res.value["linear/b"], params_map["linear/b"])

    assert isinstance(PARAMETER_ARCHIVE_JSON_CODEC.decode("{bad json"), Err)
    assert isinstance(PARAMETER_ARCHIVE_JSON_CODEC.decode("[1, 2]"), Err)
    assert isinstance(PARAMETER_ARCHIVE_JSON_CODEC.decode('{"w": 123}'), Err)
    assert isinstance(
        PARAMETER_ARCHIVE_JSON_CODEC.decode(
            '{"w": {"dtype": "float32", "shape": [-1], "flat": [1.0]}}'
        ),
        Err,
    )
    assert isinstance(
        PARAMETER_ARCHIVE_JSON_CODEC.decode(
            '{"w": {"dtype": "bad_dt", "shape": [1], "flat": [1.0]}}'
        ),
        Err,
    )

    frozen_res = params_to_frozen_archive(params_map)
    assert isinstance(frozen_res, Ok)
    archive_bytes = FROZEN_TENSOR_ARCHIVE_CODEC.encode(frozen_res.value)
    archive_dec = FROZEN_TENSOR_ARCHIVE_CODEC.decode(archive_bytes)
    assert isinstance(archive_dec, Ok) and FROZEN_TENSOR_ARCHIVE_EQ.eq(
        frozen_res.value, archive_dec.value
    )
    nan_map = {"bad": _tensor_ops.array([float("nan")])}
    assert isinstance(params_to_frozen_archive(nan_map), Err)

    # Monoid leaf folds
    leaves = [params_map["linear/w"], params_map["linear/b"]]
    assert pytree_fold_map(leaves, FLOAT_SUM_MONOID, lambda t: float(t.size)) == 6.0
    assert pytree_leaves_all(leaves, lambda t: t.size >= 2)
    assert pytree_leaves_any(leaves, lambda t: t.ndim == 2)
    assert pytree_leaves_sum(leaves, lambda t: float(t.ndim)) == 3.0

    # ProvenGraph phases (acyclic -> optimize -> schema -> sharding) and FrozenLogicalGraph
    _tensor_ops.reset_active_graph("VerifiedPaxGraph")
    _tensor_ops.set_eager_mode(False)
    try:
        x_tr = _tensor_ops.array([[1.0, 2.0], [3.0, 4.0]])
        w_tr = _tensor_ops.eye(2)
        b_tr = _tensor_ops.ones((2, 2))
        _ = _tensor_ops.exp(_tensor_ops.matmul(x_tr, w_tr) + b_tr)
        traced_graph = _tensor_ops.get_active_graph()
    finally:
        _tensor_ops.set_eager_mode(True)

    verified = compile_verified_pax_graph(traced_graph)
    assert isinstance(verified, Ok)
    frozen_g = freeze_pax_graph(verified.value.graph)
    assert FROZEN_LOGICAL_GRAPH_EQ.eq(frozen_g, frozen_g)
    assert isinstance(FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen_g), int)

    # Error branches: cycle, schema invalid, sharding invalid
    g_cycle = LogicalGraph(name="CycleGraph")
    g_cycle.add_node(LogicalNode(id="n_a", op_type="Relu", inputs=["n_b"], outputs=["n_a"]))
    g_cycle.add_node(LogicalNode(id="n_b", op_type="Relu", inputs=["n_a"], outputs=["n_b"]))
    assert isinstance(prove_pax_graph_acyclic(g_cycle), Err)
    assert isinstance(compile_verified_pax_graph(g_cycle), Err)

    g_schema = LogicalGraph(name="BadSchemaGraph", inputs=["x", "y"], outputs=["n1"])
    g_schema.add_node(LogicalNode(id="n1", op_type="Relu", inputs=["x", "y"], outputs=["n1"]))
    acyc_sch = prove_pax_graph_acyclic(g_schema)
    assert isinstance(acyc_sch, Ok)
    opt_sch = optimize_proven_pax_graph(acyc_sch.value)
    assert isinstance(upgrade_pax_graph_schema(opt_sch), Err)
    assert isinstance(compile_verified_pax_graph(g_schema), Err)

    g_shard = LogicalGraph(
        name="BadShardGraph",
        mesh=LogicalMesh(shape={"data": 2, "mdl": 2}),
        inputs=["n0"],
        outputs=["n1"],
    )
    g_shard.input_specs["n0"] = TensorSpec(shape=(2, 2), dtype=IrDType.float32)
    g_shard.add_node(
        LogicalNode(
            id="n0",
            op_type="Input",
            outputs=["n0"],
            sharding=PartitionSpec(axes=(("data",), None)),
        )
    )
    g_shard.add_node(
        LogicalNode(
            id="n1",
            op_type="Relu",
            inputs=["n0"],
            outputs=["n1"],
            sharding=PartitionSpec(axes=(None, ("mdl",))),
        )
    )
    acyc_shd = prove_pax_graph_acyclic(g_shard)
    assert isinstance(acyc_shd, Ok)
    sch_shd = upgrade_pax_graph_schema(acyc_shd.value)
    assert isinstance(sch_shd, Ok)
    assert isinstance(upgrade_pax_graph_sharding(sch_shd.value), Err)
    assert isinstance(compile_verified_pax_graph(g_shard), Err)


def test_tensor_core_jax_compiler_bridges_and_high_rank_unflatten() -> None:
    """Verify 0D-6D `_unflatten_nested`, `Tensor` JAX/compiler bridges, `WeightInit(prng_key=...)`, and `BertModel` custom augmenter."""
    assert _tensor_core._chunk_sequence([1.0, 2.0], 0) == []
    assert Tensor((), (), dtype=IrDType.float32).tolist() == 0.0
    empty_2x0 = Tensor((), (2, 0), dtype=IrDType.float32)
    assert empty_2x0.tolist() == [[], []]
    assert empty_2x0.to_compiler_tensor().shape == (2, 0)
    empty_0x2 = Tensor((), (0, 2), dtype=IrDType.float32)
    assert empty_0x2.tolist() == []
    assert empty_0x2.to_compiler_tensor().shape == (0, 2)
    empty_3d = Tensor((), (0, 2, 2), dtype=IrDType.float32)
    assert empty_3d.tolist() == []

    t_4d = _tensor_ops.ones((1, 2, 1, 2))
    assert isinstance(t_4d.tolist(), list)
    t_5d = _tensor_ops.ones((1, 1, 2, 1, 2))
    assert isinstance(t_5d.tolist(), list)
    t_6d = _tensor_ops.ones((1, 1, 1, 2, 1, 2))
    assert isinstance(t_6d.tolist(), list)

    jax_arr = t_in = _tensor_ops.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32").to_jax()
    assert _tensor_ops.asarray(jax_arr).shape == (2, 2)
    assert _tensor_ops.asarray(jax_arr, dtype="float64").dtype == IrDType.float64
    comp_arr = _tensor_ops.array([1.0, 2.0], dtype="float32").to_compiler_tensor()
    assert _tensor_ops.asarray(comp_arr).shape == (2,)
    assert _tensor_ops.asarray(comp_arr, dtype="int32").dtype == IrDType.int32
    assert _tensor_ops.asarray([jax_arr, jax_arr]).shape == (2, 2, 2)
    assert _tensor_ops.asarray([comp_arr, comp_arr]).shape == (2, 2)
    assert t_in.shape == (2, 2)

    key_a = ensure_jax_array(jax_random.PRNGKey(17))
    key_b = ensure_jax_array(jax_random.PRNGKey(29))
    w_a = WeightInit(method="normal", scale=1.0, seed=5).init_tensor((3, 3), prng_key=key_a)
    w_b = WeightInit(method="normal", scale=1.0, seed=5).init_tensor((3, 3), prng_key=key_b)
    assert w_a.shape == (3, 3) and not ZERO_PAX_TENSOR_EQ.eq(w_a, w_b)

    # Cover custom non-MaskedLmDataAugmenter branch on BertModel and StackingOverTime / RVQ branches
    bert_custom_aug = BertModel(mlm_augmenter_tpl=Identity())
    out_bert = bert_custom_aug(_tensor_ops.array([[1.0, 2.0, 3.0]]))
    assert out_bert.ndim >= 2
    stacked_no_pad = StackingOverTime(left_context=1, stride=2)(_tensor_ops.ones((1, 4, 2)))
    assert not isinstance(stacked_no_pad, tuple) and stacked_no_pad.shape == (1, 2, 4)
    rvq_custom_stack = RandomVectorQuantizer(stacking_tpl=Identity())(_tensor_ops.ones((1, 4, 2)))
    assert rvq_custom_stack[0].shape == (1, 4, 2)


def test_wave09_tier0_witnesses_and_sharding_lattice_laws() -> None:
    """Verify Wave 09 Tier-0 `ml_switcheroo_types` witnesses (`FLOAT_ORD`, `tuple_ord`, `SHARDING_LATTICE`, `ValidatedShape`)."""
    import ml_switcheroo_types as tier0

    from zero_pax import types as pax_types
    from zero_pax._algebra import (
        AXIS_NAME_EQ,
        AXIS_NAME_HASH,
        AXIS_NAME_ORD,
        CANONICAL_AXIS_INDEX_EQ,
        CANONICAL_AXIS_INDEX_HASH,
        CANONICAL_AXIS_INDEX_ORD,
        FLOAT_EQ,
        FLOAT_HASH,
        FLOAT_ORD,
        INT_ORD,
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
        SHARDING_EQ,
        SHARDING_HASH,
        SHARDING_LATTICE,
        SHARDING_MONOID,
        SHARDING_PRETTY,
        TREE_DEF_EQ,
        TREE_DEF_HASH,
        TREE_DEF_PRETTY,
        UNIT_INTERVAL_FLOAT_EQ,
        UNIT_INTERVAL_FLOAT_HASH,
        UNIT_INTERVAL_FLOAT_ORD,
        VALIDATED_SHAPE_MONOID,
        ZERO_PAX_CONV_KERNEL_LAYOUT,
        ZERO_PAX_SPATIAL_LAYOUT,
        ZERO_PAX_STATE_PARADIGM,
        AxisName,
        CanonicalAxisIndex,
        ConvKernelLayout,
        Device,
        DeviceType,
        DType,
        LogicalAxis,
        LogicalMesh,
        NonNegativeFloat,
        NonNegativeInt,
        OpSchema,
        PartitionSpec,
        PositiveInt,
        PyTreeNodeTypeclass,
        SeedU32,
        ShardingLatticeElem,
        SpatialLayout,
        StateParadigm,
        TreeDef,
        UnitIntervalFloat,
        ValidatedShape,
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

    # 1. Tier-0 class identity equivalence (no adapter copies)
    assert DType is tier0.DType and pax_types.CompilerDType is tier0.DType
    assert Device is tier0.Device and pax_types.Device is tier0.Device
    assert TreeDef is tier0.TreeDef and pax_types.TreeDef is tier0.TreeDef
    assert PyTreeNodeTypeclass is tier0.PyTreeNodeTypeclass
    assert OpSchema is tier0.OpSchema and pax_types.OpSchema is tier0.OpSchema
    assert LogicalAxis is tier0.LogicalAxis and LogicalMesh is tier0.LogicalMesh
    assert PartitionSpec is tier0.PartitionSpec
    assert ShardingLatticeElem is tier0.ShardingLatticeElem
    assert SHARDING_LATTICE is tier0.SHARDING_LATTICE
    assert SpatialLayout is tier0.SpatialLayout and ZERO_PAX_SPATIAL_LAYOUT is SpatialLayout.NHWC
    assert ConvKernelLayout is tier0.ConvKernelLayout
    assert ZERO_PAX_CONV_KERNEL_LAYOUT is ConvKernelLayout.HWIO
    assert StateParadigm is tier0.StateParadigm
    assert ZERO_PAX_STATE_PARADIGM is StateParadigm.PURE_PYTREE

    # 2. FLOAT_EQ, FLOAT_ORD, FLOAT_HASH & tuple_eq, tuple_ord, tuple_hash_witness
    assert FLOAT_EQ.eq(float("nan"), float("nan")) is True
    assert FLOAT_ORD.compare(-1.5, 2.5) is Ordering.LT
    assert FLOAT_ORD.compare(2.5, -1.5) is Ordering.GT
    assert FLOAT_ORD.compare(0.5, 0.5) is Ordering.EQ
    assert FLOAT_HASH.hash_value(0.0) == FLOAT_HASH.hash_value(-0.0)

    int_tup_ord = tuple_ord(INT_ORD)
    int_tup_eq = tuple_eq(INT_ORD.eq_witness)
    int_tup_hash = tuple_hash_witness(tier0.INT_HASH)
    assert int_tup_eq.eq((1, 2), (1, 2)) is True
    assert int_tup_eq.eq((1, 2), (1, 3)) is False
    assert int_tup_ord.compare((1, 2), (1, 3)) is Ordering.LT
    assert int_tup_ord.compare((2, 0), (1, 9)) is Ordering.GT
    assert int_tup_hash.hash_value((1, 2)) == int_tup_hash.hash_value((1, 2))

    # 3. Refined Tier-0 scalar & shape witnesses
    p_res = parse_positive_int(4)
    nn_res = parse_non_negative_int(0)
    ca_res = parse_canonical_axis(-1, 3)
    nnf_res = parse_non_negative_float(1.25)
    uif_res = parse_unit_interval_float(0.75)
    seed_res = parse_seed_u32(42)
    ax_res = parse_mesh_axis_name("data")
    assert (
        isinstance(p_res, Ok)
        and isinstance(nn_res, Ok)
        and isinstance(ca_res, Ok)
        and isinstance(nnf_res, Ok)
        and isinstance(uif_res, Ok)
        and isinstance(seed_res, Ok)
        and isinstance(ax_res, Ok)
    )
    pos_v: PositiveInt = p_res.value
    nn_v: NonNegativeInt = nn_res.value
    ca_v: CanonicalAxisIndex = ca_res.value
    nnf_v: NonNegativeFloat = nnf_res.value
    uif_v: UnitIntervalFloat = uif_res.value
    seed_v: SeedU32 = seed_res.value
    ax_v: AxisName = ax_res.value

    assert (
        POSITIVE_INT_EQ.eq(pos_v, pos_v) and POSITIVE_INT_ORD.compare(pos_v, pos_v) is Ordering.EQ
    )
    assert isinstance(POSITIVE_INT_HASH.hash_value(pos_v), int)
    assert (
        NON_NEGATIVE_INT_EQ.eq(nn_v, nn_v)
        and NON_NEGATIVE_INT_ORD.compare(nn_v, nn_v) is Ordering.EQ
    )
    assert isinstance(NON_NEGATIVE_INT_HASH.hash_value(nn_v), int)
    assert CANONICAL_AXIS_INDEX_EQ.eq(ca_v, ca_v) and int(ca_v) == 2
    assert CANONICAL_AXIS_INDEX_ORD.compare(ca_v, ca_v) is Ordering.EQ
    assert isinstance(CANONICAL_AXIS_INDEX_HASH.hash_value(ca_v), int)
    assert NON_NEGATIVE_FLOAT_EQ.eq(nnf_v, nnf_v)
    assert NON_NEGATIVE_FLOAT_ORD.compare(nnf_v, nnf_v) is Ordering.EQ
    assert isinstance(NON_NEGATIVE_FLOAT_HASH.hash_value(nnf_v), int)
    assert UNIT_INTERVAL_FLOAT_EQ.eq(uif_v, uif_v)
    assert UNIT_INTERVAL_FLOAT_ORD.compare(uif_v, uif_v) is Ordering.EQ
    assert isinstance(UNIT_INTERVAL_FLOAT_HASH.hash_value(uif_v), int)
    assert SEED_U32_EQ.eq(seed_v, seed_v) and SEED_U32_ORD.compare(seed_v, seed_v) is Ordering.EQ
    assert isinstance(SEED_U32_HASH.hash_value(seed_v), int)
    assert AXIS_NAME_EQ.eq(ax_v, ax_v) and AXIS_NAME_ORD.compare(ax_v, ax_v) is Ordering.EQ
    assert isinstance(AXIS_NAME_HASH.hash_value(ax_v), int)

    vs_res = validate_concrete_shape((2, 4))
    assert isinstance(vs_res, Valid)
    vs_a: ValidatedShape = vs_res.value
    vs_comb = VALIDATED_SHAPE_MONOID.semigroup.combine(vs_a, VALIDATED_SHAPE_MONOID.empty())
    assert VALIDATED_SHAPE_EQ.eq(vs_comb, vs_a)

    # 4. SHARDING_LATTICE, Device, and TreeDef laws
    s_bot = ShardingLatticeElem.bottom()
    s_data = ShardingLatticeElem.from_axes(("data", None))
    s_model = ShardingLatticeElem.from_axes((None, "model"))
    s_joined = SHARDING_LATTICE.join(s_data, s_model)
    assert SHARDING_EQ.eq(SHARDING_LATTICE.join(s_bot, s_data), s_data)
    assert SHARDING_EQ.eq(SHARDING_MONOID.semigroup.combine(s_data, s_model), s_joined)
    assert isinstance(SHARDING_HASH.hash_value(s_joined), int)
    assert len(SHARDING_PRETTY.render(s_joined)) > 0

    dev_cpu = Device(device_type=DeviceType.CPU, index=0)
    assert dev_cpu.device_type is DeviceType.CPU and dev_cpu.index == 0
    td_leaf = TreeDef(node_type=type(None))
    assert TREE_DEF_EQ.eq(td_leaf, td_leaf) and isinstance(TREE_DEF_HASH.hash_value(td_leaf), int)
    assert len(TREE_DEF_PRETTY.render(td_leaf)) > 0
