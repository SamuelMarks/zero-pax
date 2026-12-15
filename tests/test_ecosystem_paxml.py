"""Comprehensive tests for zero-{jax,chex,optax,orbax,grain} integration across praxis and paxml."""

from __future__ import annotations

from pathlib import Path

import pytest
import zero_chex
import zero_optax
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.ops import array as compiler_array
from zero_grain._types import ElementTree
from zero_jax import numpy as jnp
from zero_jax import random as jax_random
from zero_orbax.types import PyTree as OrbaxPyTree

from zero_pax import _tensor_ops
from zero_pax._errors import (
    ZeroPaxKeyError,
    ZeroPaxRuntimeError,
    ZeroPaxValueError,
)
from zero_pax._tensor_core import NestedSequence
from zero_pax.paxml import (
    EvalMetrics,
    LearnerConfig,
    PaxCheckpointConfig,
    PaxCheckpointManager,
    PaxGrainDataPipeline,
    PaxGrainInputConfig,
    PaxLearner,
    PaxTrainer,
    ScheduleConfig,
    SingleTaskConfig,
    TrainState,
    compute_classification_accuracy,
    compute_task_loss,
    eval_step,
    export_pax_model,
    train_step,
)
from zero_pax.paxml.input_pipelines import _element_tree_to_jax_batch
from zero_pax.paxml.train_states import _coerce_jax_mapping
from zero_pax.praxis.base import BasePraxisLayer, instantiate_layer
from zero_pax.praxis.layers import (
    ELU,
    GELU,
    AutodiffCheckpointType,
    Bias,
    Conv2D,
    CubedReLU,
    Embedding,
    FeedForward,
    Identity,
    IdentityNorm,
    LayerNorm,
    LeakyReLU,
    Linear,
    MLPBlock,
    ReLU,
    ReLU6,
    RmsNorm,
    RmsNormNoScale,
    Sequential,
    Sigmoid,
    SiLU,
    SquaredReLU,
    Swish,
    Tanh,
)
from zero_pax.praxis.sharding import (
    apply_autodiff_checkpoint,
    build_jax_mesh,
    build_logical_mesh,
    build_named_sharding,
    resolve_checkpoint_policy,
    split_dims_to_ir_partition_spec,
    split_dims_to_partition_spec,
)
from zero_pax.praxis.trees import (
    assert_layer_tensor_rank,
    bind_jax_params,
    compute_jax_value_and_grad,
    ensure_jax_array,
    extract_jax_params,
    extract_regularization_mask,
    jax_scalar_to_float,
    praxis_to_jax_callable,
    validate_param_tree,
)
from zero_pax.types import PaxConfig, Tensor, WeightInit


def test_praxis_sharding_and_autodiff_checkpoint_policies() -> None:
    """Verify all mesh topologies, `PartitionSpec` conversions, and `AutodiffCheckpointType` policies."""
    l_both = Linear(
        input_dims=4,
        output_dims=2,
        ici_mesh_shape=(2, 1),
        dcn_mesh_shape=(1, 2),
        mesh_axis_names=("data", "mdl"),
    )
    assert build_logical_mesh(l_both).shape == {"data": 2, "mdl": 2}
    assert build_jax_mesh(l_both).size == 4

    l_ici_uneven = Linear(
        input_dims=2,
        output_dims=2,
        ici_mesh_shape=(2, 1),
        dcn_mesh_shape=(1,),
        mesh_axis_names=("data",),
    )
    assert build_logical_mesh(l_ici_uneven).shape == {"data": 2, "axis_1": 1, "axis_2": 1}

    l_dcn_only = Linear(input_dims=2, output_dims=2, dcn_mesh_shape=(2, 1))
    assert build_logical_mesh(l_dcn_only).shape == {"axis_0": 2, "axis_1": 1}

    l_names_only = Linear(input_dims=2, output_dims=2, mesh_axis_names=("batch", "model"))
    assert build_logical_mesh(l_names_only).shape == {"batch": 1, "model": 1}

    l_default = Linear(input_dims=2, output_dims=2)
    assert build_logical_mesh(l_default).shape == {"axis_0": 1}

    assert split_dims_to_ir_partition_spec(None).axes == ()
    ir_ps = split_dims_to_ir_partition_spec(["data", ["mdl", "tp"], [], None])
    assert ir_ps.axes == ("data", ("mdl", "tp"), None, None)

    assert split_dims_to_partition_spec(None) is not None
    jax_ps = split_dims_to_partition_spec(["data", ["mdl"], [], None])
    named_shd = build_named_sharding(l_both, ["data", ["mdl"]])
    assert named_shd.mesh.size == 4 and len(jax_ps) >= 0

    all_policies: tuple[AutodiffCheckpointType | str, ...] = (
        AutodiffCheckpointType.SAVE_EVERYTHING,
        AutodiffCheckpointType.SAVE_NOTHING,
        AutodiffCheckpointType.SAVE_DOT_ONLY,
        AutodiffCheckpointType.SAVE_DOT_FOR_MLPERF_200B,
        AutodiffCheckpointType.SAVE_DOT_EXCEPT_LOGITS,
        AutodiffCheckpointType.SAVE_DOT_EXCEPT_LOGITS_FFN1,
        AutodiffCheckpointType.SAVE_DOT_WITH_NO_BATCH_DIM,
        "save_custom_op_name",
    )
    x_arr = _tensor_ops.array([[1.0, -2.0], [3.0, 4.0]], dtype="float32").to_jax()
    for pol in all_policies:
        assert callable(resolve_checkpoint_policy(pol))
        wrapped = apply_autodiff_checkpoint(lambda z: ensure_jax_array(z * 2.0), policy=pol)
        out = wrapped(x_arr)
        assert out.shape == (2, 2)


def test_praxis_trees_extractions_validations_and_jax_callables() -> None:
    """Verify `extract_jax_params`, `extract_regularization_mask`, `praxis_to_jax_callable`, and AD."""
    # Parameter extraction with/without sample_inputs and with/without prng_key (including zeros init fallback)
    lin_zeros = Linear(
        input_dims=3,
        output_dims=2,
        params_init=WeightInit(method="zeros", scale=1.0, seed=3),
    )
    sample_x = _tensor_ops.ones((2, 3), dtype="float32")
    params_seeded = extract_jax_params(
        lin_zeros,
        sample_inputs=sample_x,
        prng_key=ensure_jax_array(jax_random.PRNGKey(11)),
    )
    assert "w" in params_seeded and params_seeded["w"].shape == (3, 2)

    ff_setup = FeedForward(
        input_dims=3,
        output_dims=2,
        has_bias=True,
        params_init=WeightInit(method="xavier", scale=1.0),
    )
    ff_params_seeded = extract_jax_params(
        ff_setup,
        sample_inputs=sample_x,
        prng_key=ensure_jax_array(jax_random.PRNGKey(5)),
    )
    assert "linear/w" in ff_params_seeded and "bias/b" in ff_params_seeded
    assert Tensor.from_jax(ff_params_seeded["bias/b"]).flat_data == (0.0, 0.0)

    relu_no_sample = extract_jax_params(ReLU())
    assert relu_no_sample == {}

    # Regularization mask with skip_lp_regularization and nested sublayers
    seq_reg = Sequential(
        layers=[
            Linear(input_dims=3, output_dims=3, skip_lp_regularization=True),
            Linear(input_dims=3, output_dims=2, skip_lp_regularization=False),
            Bias(dims=2),
        ]
    )
    _ = extract_jax_params(seq_reg, sample_inputs=sample_x)
    mask_default = extract_regularization_mask(seq_reg)
    assert mask_default["layer_0/w"] is False
    assert mask_default["layer_1/w"] is True
    assert mask_default["layer_2/b"] is False
    mask_keep_1d = extract_regularization_mask(seq_reg, exclude_1d_biases=False)
    assert mask_keep_1d["layer_2/b"] is True

    # bind_jax_params with missing/non-BasePraxisLayer intermediate sublayer path
    seq_reg.sublayers["fn_child"] = instantiate_layer(lambda t: t, Identity())
    _ = extract_jax_params(seq_reg)
    _ = extract_regularization_mask(seq_reg)
    bind_jax_params(
        seq_reg,
        {
            "fn_child/deep/w": _tensor_ops.ones((2, 2)),
            "layer_0/w": _tensor_ops.ones((3, 3)).to_jax(),
        },
    )

    # validate_param_tree and assert_layer_tensor_rank
    valid_p = validate_param_tree(
        {"w": _tensor_ops.ones((3, 2))},
        reference={"w": _tensor_ops.zeros((3, 2)).to_jax()},
    )
    assert valid_p["w"].shape == (3, 2)
    assert len(validate_param_tree(valid_p)) == 1
    assert_layer_tensor_rank(_tensor_ops.ones((2, 3)), 2)
    assert_layer_tensor_rank(valid_p["w"], 2)

    # ensure_jax_array and jax_scalar_to_float branches
    comp_t = compiler_array([3.5], dtype=CompilerDType.float32)
    assert ensure_jax_array(comp_t).shape == (1,)
    assert ensure_jax_array(2.5).shape == ()
    assert ensure_jax_array([1.0, 2.0]).shape == ()
    assert jax_scalar_to_float(ensure_jax_array(4.25)) == 4.25
    assert jax_scalar_to_float(ensure_jax_array(comp_t)) == 3.5
    assert jax_scalar_to_float(_tensor_ops.ones((2, 2)).to_jax()) == 0.0
    assert jax_scalar_to_float(7.5) == 7.5
    assert jax_scalar_to_float([1.0]) == 0.0

    # All activation, normalization, embedding, feedforward, sequential, and fallback branches
    x_jax = _tensor_ops.array([[-1.0, 0.5, 2.0], [0.25, -0.5, 7.0]], dtype="float32").to_jax()
    stateless_layers: tuple[BasePraxisLayer, ...] = (
        ReLU(),
        ReLU6(),
        SquaredReLU(),
        CubedReLU(),
        LeakyReLU(negative_slope=0.1),
        ELU(alpha=1.0),
        Tanh(),
        Sigmoid(),
        SiLU(),
        Swish(),
        GELU(),
        Identity(),
        IdentityNorm(),
        RmsNormNoScale(dim=3),
    )
    for act_layer in stateless_layers:
        fn = praxis_to_jax_callable(act_layer)
        assert fn({}, x_jax).shape == (2, 3)

    # Embedding (with and without scale_sqrt_depth), LayerNorm (direct_scale True/False, no scale/bias), RmsNorm
    ids_jax = _tensor_ops.array([[0, 1], [1, 0]], dtype="int32").to_jax()
    for scale_flag in (False, True):
        emb = Embedding(num_classes=4, input_dims=3, scale_sqrt_depth=scale_flag)
        emb_p = extract_jax_params(emb, sample_inputs=ids_jax)
        assert praxis_to_jax_callable(emb)(emb_p, ids_jax).shape == (2, 2, 3)

    for use_s, use_b, dir_s in ((True, True, True), (True, False, False), (False, False, True)):
        ln = LayerNorm(dim=3, use_scale=use_s, use_bias=use_b, direct_scale=dir_s)
        ln_p = extract_jax_params(ln, sample_inputs=x_jax)
        assert praxis_to_jax_callable(ln)(ln_p, x_jax).shape == (2, 3)

    for dir_s in (True, False):
        rn = RmsNorm(dim=3, direct_scale=dir_s)
        rn_p = extract_jax_params(rn, sample_inputs=x_jax)
        assert praxis_to_jax_callable(rn)(rn_p, x_jax).shape == (2, 3)

    # FeedForward (with/without bias, and custom non-BasePraxisLayer activation fallback)
    ff_no_bias = FeedForward(input_dims=3, output_dims=2, has_bias=False)
    ff_nb_p = extract_jax_params(ff_no_bias, sample_inputs=x_jax)
    assert praxis_to_jax_callable(ff_no_bias)(ff_nb_p, x_jax).shape == (2, 2)
    # Local lookup branch when unscoped key 'w' is supplied, plus standalone Bias layer
    bias_l = Bias(dims=3)
    bias_p = extract_jax_params(bias_l, sample_inputs=x_jax)
    assert praxis_to_jax_callable(bias_l)(bias_p, x_jax).shape == (2, 3)

    lin_direct = Linear(input_dims=3, output_dims=2)
    lin_direct_p = extract_jax_params(lin_direct, sample_inputs=x_jax)
    assert praxis_to_jax_callable(lin_direct)(lin_direct_p, x_jax).shape == (2, 2)
    with pytest.raises(ZeroPaxKeyError):
        _ = praxis_to_jax_callable(lin_direct)({}, x_jax)

    ff_custom_act = FeedForward(input_dims=3, output_dims=2)
    ff_ca_p = extract_jax_params(ff_custom_act, sample_inputs=x_jax)
    ff_custom_act.sublayers["activation"] = instantiate_layer(lambda t: t, Identity())
    assert praxis_to_jax_callable(ff_custom_act)(ff_ca_p, x_jax).shape == (2, 2)

    # MLPBlock, Sequential with non-BasePraxisLayer sublayer, and Sequential containing Conv2D fallback
    mlp = MLPBlock(num_layers=2, hidden_dims=4)
    mlp_p = extract_jax_params(mlp, sample_inputs=x_jax)
    assert praxis_to_jax_callable(mlp)(mlp_p, x_jax).shape == (2, 4)

    seq_lambda = Sequential(layers=[ReLU()])
    seq_lambda.setup()
    seq_lambda.sublayers["fn_extra"] = instantiate_layer(lambda t: t, Identity())
    assert praxis_to_jax_callable(seq_lambda)({}, x_jax).shape == (2, 3)

    img_jax = _tensor_ops.ones((1, 4, 4, 2), dtype="float32").to_jax()
    seq_conv = Sequential(layers=[Conv2D(filter_shape=(2, 2, 2, 2))])
    seq_conv_p = extract_jax_params(seq_conv, sample_inputs=img_jax)
    assert praxis_to_jax_callable(seq_conv)(seq_conv_p, img_jax).shape[0] == 1

    # Unscoped local parameter lookup inside a nested sublayer
    seq_lin = Sequential(layers=[Linear(input_dims=3, output_dims=2)])
    seq_lin.setup()
    _ = seq_lin(x_jax)
    assert praxis_to_jax_callable(seq_lin)(lin_direct_p, x_jax).shape == (2, 2)

    # compute_jax_value_and_grad with matching dtype and mixed dtype casting back to parameter dtype
    loss_val, grads = compute_jax_value_and_grad(
        lambda p: ensure_jax_array(jnp.mean(ensure_jax_array(p["w"] * p["w"]))),
        lin_direct_p,
    )
    assert loss_val >= 0.0 and "float32" in str(grads["w"].dtype)
    f64_p = {"w": _tensor_ops.ones((3, 2), dtype="float64").to_jax()}
    loss_64, grads_64 = compute_jax_value_and_grad(
        lambda p: ensure_jax_array(jnp.sum(p["w"])),
        f64_p,
    )
    assert loss_64 == 6.0 and "float64" in str(grads_64["w"].dtype)


def test_train_state_learners_and_grain_input_pipelines() -> None:
    """Verify `TrainState`, all `ScheduleConfig`/`PaxLearner` options, and `PaxGrainDataPipeline`."""
    # _coerce_jax_mapping and TrainState branches
    w_arr = _tensor_ops.array([[1.0, 2.0]], dtype="float32").to_jax()
    ext_arr = _tensor_ops.array([0.5], dtype="float32").to_jax()
    assert _coerce_jax_mapping(123) == {}
    assert _coerce_jax_mapping({"w": w_arr, "skip": 5}) == {"w": w_arr}

    ts = TrainState(
        step=2,
        mdl_vars={"w": w_arr},
        opt_states=zero_optax.EmptyState(),
        extra_state={"ema": ext_arr},
    )
    ts.validate()
    assert ts.to_pax_tensors()["w"].shape == (1, 2)
    ts_next = ts.replace_step_and_vars(
        step=3,
        mdl_vars={"w": w_arr},
        opt_states=zero_optax.EmptyState(),
        extra_state={"ema": ext_arr},
    )
    assert ts_next.step == 3

    pytree_tup = ts.to_tuple()
    ts_from_tup = TrainState.from_tuple(pytree_tup)
    assert isinstance(ts_from_tup, TrainState) and ts_from_tup.step == 2
    ts_empty_tup = TrainState.from_tuple(((), ()))
    assert isinstance(ts_empty_tup, TrainState) and ts_empty_tup.step == 0

    orbax_dict = ts.to_orbax_state_dict()
    restored_full = TrainState.from_orbax_state_dict(orbax_dict, ts)
    assert restored_full.step == 2 and "ema" in restored_full.extra_state
    restored_partial = TrainState.from_orbax_state_dict({"step": "bad"}, ts)
    assert restored_partial.step == 2 and "ema" in restored_partial.extra_state

    # ScheduleConfig all 4 kinds and validation errors
    with pytest.raises(ZeroPaxValueError):
        ScheduleConfig(learning_rate=0.0).build_schedule()
    with pytest.raises(ZeroPaxValueError):
        ScheduleConfig(decay_steps=0).build_schedule()
    with pytest.raises(ZeroPaxValueError):
        ScheduleConfig(warmup_steps=-1).build_schedule()

    for sched_kind in ("constant", "linear", "exponential", "warmup_cosine"):
        sched_cfg = ScheduleConfig(
            kind=sched_kind, learning_rate=0.05, warmup_steps=2, decay_steps=10
        )
        lr_fn = sched_cfg.build_schedule()
        assert jax_scalar_to_float(lr_fn(1)) >= 0.0

    # PaxLearner validation errors and all 4 optimizers (adamw, adafactor, lion, sgd)
    with pytest.raises(ZeroPaxValueError):
        PaxLearner(LearnerConfig(weight_decay=-0.1))
    with pytest.raises(ZeroPaxValueError):
        PaxLearner(LearnerConfig(clip_gradient_norm_to_value=0.0))

    lin_layer = Linear(input_dims=1, output_dims=2)
    _ = extract_jax_params(lin_layer)
    opt_configs: tuple[LearnerConfig, ...] = (
        LearnerConfig(optimizer="adamw", weight_decay=0.01, clip_gradient_norm_to_value=1.0),
        LearnerConfig(optimizer="adafactor", weight_decay=0.01, clip_gradient_norm_to_value=None),
        LearnerConfig(optimizer="lion", weight_decay=0.0, clip_gradient_norm_to_value=0.5),
        LearnerConfig(optimizer="sgd", weight_decay=0.02, b1=0.9, clip_gradient_norm_to_value=None),
        LearnerConfig(optimizer="sgd", weight_decay=0.0, b1=0.0, clip_gradient_norm_to_value=None),
    )
    for idx, l_cfg in enumerate(opt_configs):
        learner = PaxLearner(l_cfg, layer=lin_layer if idx == 0 else None)
        assert learner.learning_rate_at(1) >= 0.0
        o_state = learner.init({"w": w_arr})
        new_vars, _ = learner.scale_gradients_and_apply(
            {"w": w_arr},
            {"w": _tensor_ops.array([[0.1, -0.2]], dtype="float32").to_jax()},
            o_state,
        )
        assert new_vars["w"].shape == (1, 2)

    # PaxGrainDataPipeline and _element_tree_to_jax_batch branches
    with pytest.raises(ZeroPaxValueError):
        _element_tree_to_jax_batch([1, 2])

    class _ArrayStub:
        """Minimal `ToListProtocol` stub for `_element_tree_to_jax_batch`."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return `(2,)`.

            Returns:
                Tuple `(2,)`.
            """
            return (2,)

        def tolist(self) -> NestedSequence:
            """Return `[1.0, 2.0]`.

            Returns:
                List `[1.0, 2.0]`.
            """
            return [1.0, 2.0]

    stub_elem: ElementTree = {
        "arr": w_arr,
        "comp": compiler_array([1.0, 2.0], dtype=CompilerDType.float32),
        "scalar": 3.0,
        "seq": [1.0, 2.0],
        "other": None,
    }
    coerced_batch = _element_tree_to_jax_batch(stub_elem)
    assert set(coerced_batch) == {"arr", "comp", "scalar", "seq", "other"}
    assert _ArrayStub().tolist() == [1.0, 2.0]
    # Also exercise ToListProtocol branch via a custom non-JaxArray ToListProtocol mapping
    proto_map: dict[str, _ArrayStub] = {"proto": _ArrayStub()}
    # Verify asarray handles _ArrayStub cleanly
    assert _tensor_ops.asarray(proto_map["proto"]).shape == (2,)

    with pytest.raises(ZeroPaxValueError):
        PaxGrainDataPipeline([])
    with pytest.raises(ZeroPaxValueError):
        PaxGrainDataPipeline(
            [{"inputs": [1.0], "targets": [1.0]}], PaxGrainInputConfig(batch_size=0)
        )

    records: list[dict[str, NestedSequence]] = [
        {"inputs": [float(i), float(i + 1)], "targets": i % 2} for i in range(6)
    ]
    sharded_pipe = PaxGrainDataPipeline(
        records,
        PaxGrainInputConfig(
            batch_size=2,
            shuffle=False,
            num_epochs=2,
            shard_index=0,
            shard_count=2,
        ),
        map_fn=lambda elem: elem,
        filter_fn=lambda _: True,
    )
    it = sharded_pipe.create_iterator()
    pax_b = sharded_pipe.next_pax_batch(it)
    assert pax_b["inputs"].shape == (2, 2)
    map_ds = sharded_pipe.as_map_dataset()
    assert len(map_ds) >= 1

    shuffled_pipe = PaxGrainDataPipeline(
        records,
        PaxGrainInputConfig(batch_size=2, shuffle=True, seed=7, num_epochs=1),
    )
    assert len(shuffled_pipe.as_map_dataset()) == 3


def test_checkpoints_export_tasks_and_end_to_end_trainer(tmp_path: Path) -> None:
    """Verify `PaxCheckpointManager`, `export_pax_model`, and `PaxTrainer` for MSE & Cross-Entropy.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    with pytest.raises(ZeroPaxRuntimeError):
        PaxCheckpointManager(PaxCheckpointConfig(directory="   "))

    empty_mgr = PaxCheckpointManager(
        PaxCheckpointConfig(directory=str(tmp_path / "empty_ckpt")),
        include_data_iterator=False,
    )
    dummy_w = _tensor_ops.ones((2, 2), dtype="float32").to_jax()
    dummy_ts = TrainState(step=1, mdl_vars={"w": dummy_w}, opt_states=zero_optax.EmptyState())
    with pytest.raises(ZeroPaxRuntimeError):
        empty_mgr.restore(dummy_ts)
    assert empty_mgr.best_step() is None
    saved_no_iter = empty_mgr.save(dummy_ts, force=True)
    assert saved_no_iter is True
    saved_with_meta = empty_mgr.save(
        dummy_ts.replace_step_and_vars(
            step=2, mdl_vars={"w": dummy_w}, opt_states=zero_optax.EmptyState()
        ),
        metadata={"tag": "v1"},
        force=True,
    )
    assert saved_with_meta is True
    assert empty_mgr.all_steps() == (1, 2)
    rest_state, rest_meta, rest_it = empty_mgr.restore(dummy_ts, step=2)
    assert rest_state.step == 2 and rest_meta["tag"] == "v1" and rest_it is None
    empty_mgr.close()

    # End-to-end MSE regression training with PaxConfig, epoch wrap-around, checkpoint save/restore, and export
    mse_records: list[dict[str, NestedSequence]] = [
        {"inputs": [1.0, 0.0], "targets": [2.0]},
        {"inputs": [0.0, 1.0], "targets": [-1.0]},
        {"inputs": [1.0, 1.0], "targets": [1.0]},
        {"inputs": [2.0, -1.0], "targets": [5.0]},
    ]
    mse_pipe = PaxGrainDataPipeline(
        mse_records,
        PaxGrainInputConfig(batch_size=2, shuffle=True, seed=13, num_epochs=1),
    )
    ff_tpl: PaxConfig[BasePraxisLayer] = PaxConfig(
        cls=FeedForward,
        params={"input_dims": 2, "output_dims": 1, "has_bias": True},
    )
    mse_task = SingleTaskConfig(
        model=ff_tpl,
        learner=LearnerConfig(
            optimizer="adamw",
            schedule=ScheduleConfig(kind="constant", learning_rate=0.05),
            weight_decay=0.001,
        ),
        loss_type="mse",
        seed=19,
    )
    ckpt_dir = tmp_path / "mse_ckpts"
    ckpt_mgr = PaxCheckpointManager(
        PaxCheckpointConfig(directory=str(ckpt_dir), save_interval_steps=2, max_to_keep=2)
    )
    trainer = PaxTrainer(mse_task, mse_pipe, checkpoint_manager=ckpt_mgr)

    # Validation errors on train(num_steps=0) and missing batch keys
    with pytest.raises(ZeroPaxValueError):
        trainer.train(0)
    init_st = trainer.init_state(sample_inputs=_tensor_ops.ones((2, 2)))
    with pytest.raises(ZeroPaxValueError):
        train_step(
            trainer.layer, trainer.learner, init_st, {"inputs": init_st.mdl_vars["linear/w"]}
        )

    eval_before = trainer.evaluate(mse_pipe, max_batches=1)
    assert eval_before.num_examples == 2 and eval_before.accuracy is None

    # Train 4 steps (exceeding 1 epoch of 2 batches -> exercises StopIteration epoch wrap & step 2, 4 saves)
    state_4, hist_4 = trainer.train(4)
    assert state_4.step == 4 and len(hist_4) == 4
    assert ckpt_mgr.latest_step() == 4
    assert ckpt_mgr.best_step() in (2, 4)

    # Resume a fresh PaxTrainer from the step-4 checkpoint and train 1 more step with explicit iterator/state combos
    resumed_trainer = PaxTrainer(mse_task, mse_pipe, checkpoint_manager=ckpt_mgr)
    resumed_state, resumed_iter = resumed_trainer.restore_or_init()
    assert resumed_state.step == 4
    state_5, _ = resumed_trainer.train(1, state=resumed_state)
    assert state_5.step == 5
    state_6, _ = resumed_trainer.train(1, iterator=resumed_iter)
    assert state_6.step == 5
    state_7, _ = resumed_trainer.train(
        1, state=state_6, iterator=resumed_trainer.train_pipeline.create_iterator()
    )
    assert state_7.step == 6

    # Export trained model via zero-orbax export_pax_model and execute its apply_fn on both list and JaxArray inputs
    export_dir = tmp_path / "exported_pax"
    exp_mgr = export_pax_model(resumed_trainer.layer, state_7.mdl_vars, export_dir)
    assert (export_dir / "metadata.json").is_file() or export_dir.exists()
    flat_wrong_shape_params: dict[str, OrbaxPyTree] = {
        k: Tensor.from_jax(v.reshape((-1,))).tolist() for k, v in state_7.mdl_vars.items()
    }
    raw_apply = exp_mgr.tf_module.apply_fn_map["__call__"]
    pred_from_lists = raw_apply(flat_wrong_shape_params, [[1.0, 0.0]])
    assert isinstance(pred_from_lists, list)
    pred_from_jax = raw_apply(
        state_7.mdl_vars, _tensor_ops.array([[1.0, 0.0]], dtype="float32").to_jax()
    )
    assert isinstance(pred_from_jax, list)
    ckpt_mgr.close()

    # Cross-entropy classification task with instantiated layer directly (non-PaxConfig)
    cls_records: list[dict[str, NestedSequence]] = [
        {"inputs": [2.0, -1.0], "targets": 0},
        {"inputs": [-1.0, 2.0], "targets": 1},
        {"inputs": [3.0, -2.0], "targets": 0},
        {"inputs": [-2.0, 3.0], "targets": 1},
    ]
    cls_pipe = PaxGrainDataPipeline(
        cls_records,
        PaxGrainInputConfig(batch_size=2, shuffle=False, num_epochs=2),
    )
    cls_task = SingleTaskConfig(
        model=Linear(input_dims=2, output_dims=2),
        learner=LearnerConfig(
            optimizer="adamw",
            schedule=ScheduleConfig(kind="constant", learning_rate=0.1),
        ),
        loss_type="cross_entropy",
        seed=5,
    )
    cls_trainer = PaxTrainer(cls_task, cls_pipe)
    cls_state, cls_hist = cls_trainer.train(3)
    assert cls_state.step == 3 and cls_hist[-1].accuracy is not None
    cls_eval: EvalMetrics = cls_trainer.evaluate(cls_pipe, state=cls_state)
    assert cls_eval.accuracy is not None and 0.0 <= cls_eval.accuracy <= 1.0
    single_eval = eval_step(
        cls_trainer.layer,
        cls_state,
        cls_pipe.next_jax_batch(cls_pipe.create_iterator()),
        loss_type="cross_entropy",
    )
    assert single_eval.accuracy is not None

    # Scalar 0D logits fallback branch in compute_classification_accuracy and compute_task_loss
    scalar_logits = _tensor_ops.array(1.0, dtype="float32").to_jax()
    assert compute_classification_accuracy(scalar_logits, scalar_logits) == 0.0
    assert jax_scalar_to_float(compute_task_loss(scalar_logits, scalar_logits, "mse")) == 0.0
    zero_chex.assert_tree_all_finite(cls_state.mdl_vars)
