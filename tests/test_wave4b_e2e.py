"""End-to-end Wave 4B verification across eager IR audit, AoT ProvenGraph parity, grad_proven, and paxml MNIST."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import zero_chex
from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.dtype import DType as CompilerCoreDType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig as CompilerTensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_ir import Err, Ok, TensorSpec, Valid
from pydantic import Field
from zero_jax import numpy as jnp
from zero_jax import random as jax_random
from zero_jax.api._graph_eval import canonicalize_graph_for_onnx, evaluate_jax_graph

import zero_pax
from zero_pax import Tensor, _ops, _tensor_core, ops
from zero_pax._algebra import (
    ZERO_PAX_DIALECT_CONTRACT,
    ZERO_PAX_TENSOR_ISO,
    PurePaxLayerModule,
    ZeroPaxKeyError,
    ZeroPaxValueError,
    functionalize_pax_module,
    hydrate_pax_layer_from_archive,
    verify_zero_pax_dialect_contract,
)
from zero_pax._tensor_core import NestedSequence
from zero_pax.paxml import (
    LearnerConfig,
    PaxGrainDataPipeline,
    PaxGrainInputConfig,
    PaxLearner,
    PaxTrainer,
    ScheduleConfig,
    SingleTaskConfig,
    TrainState,
    compute_task_loss,
    train_step,
)
from zero_pax.paxml.train_states import _coerce_state_dict_tree
from zero_pax.praxis.base import BasePraxisLayer, LayerTpl
from zero_pax.praxis.layers import (
    GELU,
    AttentionProjection,
    BatchNorm,
    Bias,
    Conv2D,
    DotProductAttention,
    Dropout,
    Embedding,
    FeedForward,
    GlobalPooling,
    GroupedQueryAttention,
    GroupNorm,
    Identity,
    LayerNorm,
    Linear,
    MLPBlock,
    ReLU,
    RmsNorm,
    SiLU,
    TrainablePositionalEmbedding,
    TransformerFeedForward,
)
from zero_pax.praxis.trees import extract_jax_params, jax_scalar_to_float
from zero_pax.types import TensorOrScalar, WeightInit


def _flatten_tree_bindings(
    tree: TensorTree,
    prefix: str,
    counter: list[int],
    out: dict[str, OpValue],
) -> None:
    """Populate `out` with `{f'{prefix}_{idx}': leaf.to_backend_array()}` matching `_pack_tree_as_proxies`.

    Args:
        tree: Nested `TensorTree` from `FunctionalizedModule`.
        prefix: Input identifier prefix (`'param'` or `'buffer'`).
        counter: Single-element mutable leaf index counter.
        out: Target dictionary mapping graph input IDs to backend array values.
    """
    if isinstance(tree, CompilerTensor):
        idx = counter[0]
        counter[0] += 1
        out[f"{prefix}_{idx}"] = tree.to_backend_array()
        return
    if isinstance(tree, Mapping):
        for key in sorted(tree.keys()):
            _flatten_tree_bindings(tree[key], prefix, counter, out)
        return
    for item in tree:
        _flatten_tree_bindings(item, prefix, counter, out)


def _assert_aot_proven_parity_and_grad(
    label: str,
    model: BasePraxisLayer,
    sample_input: Tensor,
) -> None:
    """Verify eager-vs-AoT float-for-float parity, `ProvenGraph[FullyVerifiedPhase]`, and `grad_proven`.

    Args:
        label: Human-readable architecture identifier for diagnostics.
        model: Composite `BasePraxisLayer` workload returning a differentiable scalar or tensor output.
        sample_input: Concrete sample input `Tensor`.
    """
    eager_out = model(sample_input)
    assert eager_out._cached_flat is None, (
        f"{label}: eager forward unexpectedly materialized flat_data"
    )

    func_res = ZERO_PAX_DIALECT_CONTRACT.functionalize_module(model)
    assert isinstance(func_res, Ok), f"{label}: functionalize_module failed: {func_res}"
    f_mod = func_res.value

    spec = TensorSpec(shape=sample_input.shape, dtype=sample_input.dtype)
    proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_PAX_DIALECT_CONTRACT,
        model,
        (spec,),
        name=f"ZeroPax_{label}",
    )
    assert isinstance(proven_res, Ok), f"{label}: prove_fully_verified failed: {proven_res}"
    proven_graph = proven_res.value

    bindings: dict[str, OpValue] = {}
    _flatten_tree_bindings(f_mod.trainable_params, "param", [0], bindings)
    _flatten_tree_bindings(f_mod.non_trainable_buffers, "buffer", [0], bindings)
    bindings["input_0"] = sample_input.to_compiler_tensor().to_backend_array()

    canon_fwd = canonicalize_graph_for_onnx(proven_graph.graph)
    eval_outputs = evaluate_jax_graph(canon_fwd, bindings)
    out_id = canon_fwd.outputs[0]
    aot_tensor = Tensor.from_compiler_tensor(ensure_tensor(compiler_array(eval_outputs[out_id])))
    zero_chex.assert_trees_all_close(
        aot_tensor.to_jax(),
        eager_out.to_jax(),
        rtol=1e-5,
        atol=1e-5,
    )

    param_ids = [pid for pid in proven_graph.graph.inputs if pid.startswith("param_")]
    assert len(param_ids) > 0, f"{label}: expected at least one trainable parameter input"
    grad_res = grad_proven(
        proven_graph,
        wrt=param_ids,
        output_id=proven_graph.graph.outputs[0],
    )
    assert isinstance(grad_res, Ok), f"{label}: grad_proven failed: {grad_res}"
    grad_graph = grad_res.value
    assert len(grad_graph.graph.outputs) == len(param_ids)


class ZeroPaxMLP(BasePraxisLayer):
    """Composite MLP workload backed by Praxis `MLPBlock` and `Linear` projection.

    Attributes:
        mlp: Two-layer Praxis `MLPBlock` feature extractor.
        head: Output `Linear` regression/classification head.
    """

    mlp: MLPBlock = Field(
        default_factory=lambda: MLPBlock(
            hidden_dims=6,
            params_init=WeightInit(method="xavier", seed=3),
        )
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=6,
            output_dims=2,
            params_init=WeightInit(method="xavier", seed=5),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Compute scalar mean-squared energy over `head(mlp(inputs))`.

        Args:
            inputs: Input batch tensor of shape `[B, 4]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        logits = self.head(self.mlp(inputs))
        return _ops.mean(logits * logits)


class ZeroPaxCNN(BasePraxisLayer):
    """Composite NHWC/HWIO CNN workload with `Conv2D`, `BatchNorm`, `ReLU`, `GlobalPooling`, and `Linear`.

    Attributes:
        conv: 2D spatial `Conv2D` layer (`NHWC` activations, `HWIO` kernel).
        bn: `BatchNorm` layer tracking `moving_mean` and `moving_variance` in `non_trainable_buffers`.
        act: `ReLU` nonlinearity.
        pool: Spatial `GlobalPooling` (`AVG` over `(1, 2)`).
        head: Output `Linear` classification head.
    """

    conv: Conv2D = Field(
        default_factory=lambda: Conv2D(
            filter_shape=(2, 2, 2, 4),
            filter_stride=(1, 1),
            padding="SAME",
            params_init=WeightInit(method="xavier", seed=7),
        )
    )
    bn: BatchNorm = Field(default_factory=lambda: BatchNorm(dim=4))
    act: ReLU = Field(default_factory=ReLU)
    pool: GlobalPooling = Field(
        default_factory=lambda: GlobalPooling(pooling_type="AVG", pooling_dims=(1, 2))
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=4,
            output_dims=3,
            params_init=WeightInit(method="xavier", seed=11),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Compute scalar objective over `head(pool(act(bn(conv(inputs)))))`.

        Args:
            inputs: Input NHWC image batch of shape `[B, H, W, C]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        feats = self.pool(self.act(self.bn(self.conv(inputs))))
        logits = self.head(feats)
        return _ops.mean(logits * logits)


class ZeroPaxNanoGPT(BasePraxisLayer):
    """Mini NanoGPT causal decoder block using Praxis `Embedding`, `LayerNorm`, `DotProductAttention`, and `GELU` FFN.

    Attributes:
        tok_emb: Token `Embedding` routed via `take` / `Gather`.
        pos_emb: `TrainablePositionalEmbedding` table.
        ln1: Pre-attention `LayerNorm`.
        attn: Causal `DotProductAttention` with `decode_cache=False`.
        ln2: Pre-FFN `LayerNorm`.
        ffn: `TransformerFeedForward` with `GELU` activation.
        head: Vocabulary `Linear` projection head.
    """

    tok_emb: Embedding = Field(
        default_factory=lambda: Embedding(
            num_classes=8,
            input_dims=4,
            params_init=WeightInit(method="xavier", seed=13),
        )
    )
    pos_emb: TrainablePositionalEmbedding = Field(
        default_factory=lambda: TrainablePositionalEmbedding(
            max_seq_length=4,
            embedding_dims=4,
            lookup_style="INDEX",
            params_init=WeightInit(method="xavier", seed=17),
        )
    )
    ln1: LayerNorm = Field(default_factory=lambda: LayerNorm(dim=4))
    attn: DotProductAttention = Field(
        default_factory=lambda: DotProductAttention(
            input_dim=4,
            hidden_dim=4,
            num_heads=2,
            decode_cache=False,
            params_init=WeightInit(method="xavier", seed=19),
        )
    )
    ln2: LayerNorm = Field(default_factory=lambda: LayerNorm(dim=4))
    ffn: TransformerFeedForward = Field(
        default_factory=lambda: TransformerFeedForward(
            input_dims=4,
            hidden_dims=8,
            activation_tpl=GELU(),
            params_init=WeightInit(method="xavier", seed=23),
        )
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=4,
            output_dims=8,
            params_init=WeightInit(method="xavier", seed=29),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Execute causal GPT block forward pass and return scalar mean squared logit energy.

        Args:
            inputs: Integer token IDs of shape `[B, 3]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        ids_t = _ops.asarray(inputs)
        seq_len = ids_t.shape[1]
        x = self.tok_emb.emb_lookup(ids_t) + self.pos_emb(seq_length=seq_len)
        n1 = self.ln1(x)
        idx = _ops.arange(seq_len)
        causal_bias = _ops.where(
            _ops.reshape(idx, (1, 1, seq_len, 1)) >= _ops.reshape(idx, (1, 1, 1, seq_len)),
            0.0,
            -1e9,
        )
        h = x + self.attn(n1, n1, n1, causal_bias)
        h = h + self.ffn(self.ln2(h))
        logits = self.head(h)
        return _ops.mean(logits * logits)


class ZeroPaxGemma4(BasePraxisLayer):
    """Mini Gemma 4 block using scaled `Embedding`, `RmsNorm`, RoPE+softcap `GroupedQueryAttention`, and GeGLU FFN.

    Attributes:
        tok_emb: √D-scaled token `Embedding`.
        norm1: Pre-attention `RmsNorm`.
        attn: `GroupedQueryAttention` with RoPE and `atten_logit_cap=50.0`.
        norm2: Pre-FFN `RmsNorm`.
        ffn: GeGLU `TransformerFeedForward`.
        head: Softcapped `Linear` output head.
    """

    tok_emb: Embedding = Field(
        default_factory=lambda: Embedding(
            num_classes=8,
            input_dims=4,
            scale_sqrt_depth=True,
            params_init=WeightInit(method="xavier", seed=31),
        )
    )
    norm1: RmsNorm = Field(default_factory=lambda: RmsNorm(dim=4))
    attn: GroupedQueryAttention = Field(
        default_factory=lambda: GroupedQueryAttention(
            input_dim=4,
            hidden_dim=4,
            num_heads=2,
            num_kv_heads=1,
            use_rotary_position_emb=True,
            atten_logit_cap=50.0,
            params_init=WeightInit(method="xavier", seed=37),
        )
    )
    norm2: RmsNorm = Field(default_factory=lambda: RmsNorm(dim=4))
    ffn: TransformerFeedForward = Field(
        default_factory=lambda: TransformerFeedForward(
            input_dims=4,
            hidden_dims=6,
            use_gated_activation=True,
            activation_tpl=GELU(),
            params_init=WeightInit(method="xavier", seed=41),
        )
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=4,
            output_dims=8,
            params_init=WeightInit(method="xavier", seed=43),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Execute Gemma 4 forward block with logit softcapping and return scalar objective.

        Args:
            inputs: Integer token IDs of shape `[B, T]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        h = self.tok_emb.emb_lookup(inputs)
        h = h + self.attn(self.norm1(h))
        h = h + self.ffn(self.norm2(h))
        logits = 30.0 * _ops.tanh(self.head(h) / 30.0)
        return _ops.mean(logits * logits)


class ZeroPaxQwen3(BasePraxisLayer):
    """Mini Qwen 3 block using `RmsNorm`, QK-norm + `rope_theta=1e6` `GroupedQueryAttention`, and SwiGLU FFN.

    Attributes:
        tok_emb: Token `Embedding` routed via `take` / `Gather`.
        norm1: Pre-attention `RmsNorm`.
        attn: `GroupedQueryAttention` with `qk_norm=True` and `rope_theta=1000000.0`.
        norm2: Pre-FFN `RmsNorm`.
        ffn: SwiGLU `TransformerFeedForward` (`SiLU` gated activation).
        head: Vocabulary `Linear` projection head.
    """

    tok_emb: Embedding = Field(
        default_factory=lambda: Embedding(
            num_classes=8,
            input_dims=4,
            params_init=WeightInit(method="xavier", seed=47),
        )
    )
    norm1: RmsNorm = Field(default_factory=lambda: RmsNorm(dim=4))
    attn: GroupedQueryAttention = Field(
        default_factory=lambda: GroupedQueryAttention(
            input_dim=4,
            hidden_dim=4,
            num_heads=2,
            num_kv_heads=1,
            qk_norm=True,
            use_rotary_position_emb=True,
            rope_theta=1_000_000.0,
            params_init=WeightInit(method="xavier", seed=53),
        )
    )
    norm2: RmsNorm = Field(default_factory=lambda: RmsNorm(dim=4))
    ffn: TransformerFeedForward = Field(
        default_factory=lambda: TransformerFeedForward(
            input_dims=4,
            hidden_dims=6,
            use_gated_activation=True,
            activation_tpl=SiLU(),
            params_init=WeightInit(method="xavier", seed=59),
        )
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=4,
            output_dims=8,
            params_init=WeightInit(method="xavier", seed=61),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Execute Qwen 3 forward block and return scalar objective.

        Args:
            inputs: Integer token IDs of shape `[B, T]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        h = self.tok_emb.emb_lookup(inputs)
        h = h + self.attn(self.norm1(h))
        h = h + self.ffn(self.norm2(h))
        logits = self.head(h)
        return _ops.mean(logits * logits)


class ZeroPaxMnistClassifier(BasePraxisLayer):
    """Mini-MNIST NHWC image classifier (`Conv2D -> BatchNorm -> ReLU -> GlobalPooling -> Linear`).

    Attributes:
        conv: 2D `Conv2D` feature extractor (`NHWC`, `HWIO`).
        bn: `BatchNorm` channel normalization.
        act: `ReLU` activation.
        pool: Spatial `GlobalPooling` (`AVG` over `(1, 2)`).
        head: 3-class `Linear` logits head.
    """

    conv: Conv2D = Field(
        default_factory=lambda: Conv2D(
            filter_shape=(2, 2, 1, 4),
            filter_stride=(1, 1),
            padding="SAME",
            params_init=WeightInit(method="xavier", seed=67),
        )
    )
    bn: BatchNorm = Field(default_factory=lambda: BatchNorm(dim=4))
    act: ReLU = Field(default_factory=ReLU)
    pool: GlobalPooling = Field(
        default_factory=lambda: GlobalPooling(pooling_type="AVG", pooling_dims=(1, 2))
    )
    head: Linear = Field(
        default_factory=lambda: Linear(
            input_dims=4,
            output_dims=3,
            params_init=WeightInit(method="xavier", seed=71),
        )
    )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Predict class logits `[B, 3]` from NHWC mini-MNIST images `[B, 4, 4, 1]`.

        Args:
            inputs: NHWC image batch tensor of shape `[B, 4, 4, 1]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Class logits `Tensor` of shape `[B, 3]`.
        """
        _ = (args, kwargs)
        return self.head(self.pool(self.act(self.bn(self.conv(inputs)))))


class ZeroPaxMnistLossModule(BasePraxisLayer):
    """Differentiable MNIST cross-entropy training objective module for AoT `ProvenGraph` + `grad_proven`.

    Attributes:
        classifier: Underlying `ZeroPaxMnistClassifier` sublayer.
    """

    classifier: ZeroPaxMnistClassifier = Field(default_factory=ZeroPaxMnistClassifier)

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Compute mean cross-entropy loss over `classifier(inputs)` against fixed mini-batch targets `[0, 2]`.

        Args:
            inputs: NHWC image batch tensor of shape `[2, 4, 4, 1]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar cross-entropy loss `Tensor`.
        """
        _ = (args, kwargs)
        logits = self.classifier(inputs)
        max_l = _ops.max(logits, axis=-1, keepdims=True)
        shifted = logits - max_l
        log_probs = shifted - _ops.log(_ops.sum(_ops.exp(shifted), axis=-1, keepdims=True))
        targets = _ops.one_hot(_ops.asarray([0, 2], dtype="int32"), 3, dtype=logits.dtype)
        per_ex = -_ops.sum(targets * log_probs, axis=-1)
        return _ops.mean(per_ex)


def test_wave4b_eager_ir_audit_and_zero_copy_lazy_flat_data() -> None:
    """Verify every Praxis op/layer increments `get_eager_ir_step_count()` with zero eager `.flat_data` copies."""
    law_res = verify_zero_pax_dialect_contract()
    assert isinstance(law_res, Valid)

    with eager_ir_audit_scope():
        s0 = get_eager_ir_step_count()
        a = _ops.ones((2, 4))
        b = _ops.full((2, 4), 2.5)
        c = (a + b) * 0.5 - _ops.zeros((2, 4))
        s1 = get_eager_ir_step_count()
        assert s1 > s0
        assert c._cached_flat is None

        # Zero-copy bridges: CompilerTensor <-> Tensor <-> JaxArray & ZERO_PAX_TENSOR_ISO
        ct = c.to_compiler_tensor()
        assert c._cached_flat is None
        wrapped_ct = Tensor.from_compiler_tensor(ct)
        assert wrapped_ct._compiler_tensor is ct
        assert wrapped_ct._cached_flat is None

        jx = c.to_jax()
        assert c._cached_flat is None
        wrapped_jx = Tensor.from_jax(jx)
        assert wrapped_jx._cached_flat is None
        via_asarray = _ops.asarray(jx)
        assert via_asarray._cached_flat is None

        iso_res = ZERO_PAX_TENSOR_ISO.to_target(c)
        assert isinstance(iso_res, Ok)
        assert iso_res.value is ct
        iso_back_res = ZERO_PAX_TENSOR_ISO.from_target(iso_res.value)
        assert isinstance(iso_back_res, Ok)
        assert iso_back_res.value._compiler_tensor is ct
        assert iso_back_res.value._cached_flat is None

        # Embedding Gather (`take`) routing & lazy host buffer invariance
        emb = Embedding(
            num_classes=8,
            input_dims=4,
            params_init=WeightInit(method="xavier", seed=3),
        )
        ids = _ops.asarray([[1, 3, 5], [0, 2, 7]], dtype="int32")
        s_before_emb = get_eager_ir_step_count()
        emb_out = emb.emb_lookup(ids)
        assert get_eager_ir_step_count() > s_before_emb
        assert emb_out.shape == (2, 3, 4)
        assert emb_out._cached_flat is None

        # Conv2D (`conv_general_dilated`) + BatchNorm (`non_trainable_buffers` separation)
        img = _ops.ones((2, 4, 4, 2))
        conv = Conv2D(
            filter_shape=(2, 2, 2, 4),
            filter_stride=(1, 1),
            padding="SAME",
            params_init=WeightInit(method="xavier", seed=5),
        )
        s_before_conv = get_eager_ir_step_count()
        conv_out = conv(img)
        assert get_eager_ir_step_count() > s_before_conv
        assert conv_out.shape == (2, 4, 4, 4)
        assert conv_out._cached_flat is None

        bn = BatchNorm(dim=4)
        s_before_bn = get_eager_ir_step_count()
        bn_out = bn(conv_out)
        assert get_eager_ir_step_count() > s_before_bn
        assert bn_out._cached_flat is None
        assert set(bn.params.keys()) == {"beta", "gamma"}
        assert set(bn.non_trainable_buffers.keys()) == {"moving_mean", "moving_variance"}

        # DotProductAttention: decode_cache only updates buffers when is_decoding=True
        dpa = DotProductAttention(
            input_dim=4,
            hidden_dim=4,
            num_heads=2,
            params_init=WeightInit(method="xavier", seed=7),
        )
        s_before_dpa = get_eager_ir_step_count()
        dpa_out = dpa(emb_out, emb_out, emb_out)
        assert get_eager_ir_step_count() > s_before_dpa
        assert dpa_out._cached_flat is None
        assert "key_state" not in dpa.params
        assert "key_state" not in dpa.non_trainable_buffers
        _ = dpa(emb_out, emb_out, emb_out, is_decoding=True)
        assert "key_state" in dpa.non_trainable_buffers
        assert "value_state" in dpa.non_trainable_buffers
        assert "key_state" not in dpa.params

        # GroupedQueryAttention with QK-norm + configurable rope_theta + FeedForward / TransformerFeedForward
        gqa = GroupedQueryAttention(
            input_dim=4,
            hidden_dim=4,
            num_heads=2,
            num_kv_heads=1,
            qk_norm=True,
            use_rotary_position_emb=True,
            rope_theta=1_000_000.0,
            params_init=WeightInit(method="xavier", seed=11),
        )
        s_before_gqa = get_eager_ir_step_count()
        gqa_out = gqa(emb_out)
        assert get_eager_ir_step_count() > s_before_gqa
        assert gqa_out.shape == (2, 3, 4)
        assert gqa_out._cached_flat is None

        ff = FeedForward(input_dims=4, output_dims=4)
        tff = TransformerFeedForward(input_dims=4, hidden_dims=6, use_gated_activation=True)
        s_before_ff = get_eager_ir_step_count()
        ff_out = tff(ff(gqa_out))
        assert get_eager_ir_step_count() > s_before_ff
        assert "activation_out" not in ff.params
        assert "ffn_layer2_out" not in tff.params
        assert ff_out._cached_flat is None


def test_wave4b_aot_proven_graph_parity_and_grad_across_architectures() -> None:
    """Verify AoT `ProvenGraph[FullyVerifiedPhase]`, float-for-float parity, and `grad_proven` on all 5 models."""
    x_mlp = _ops.asarray([[0.5, -1.0, 1.5, 0.25], [-0.5, 0.75, -0.25, 1.25]], dtype="float32")
    _assert_aot_proven_parity_and_grad("MLP", ZeroPaxMLP(), x_mlp)

    x_cnn = _ops.asarray(
        [
            [
                [[1.0, -0.5], [0.5, 0.25], [-0.25, 1.0]],
                [[0.0, 1.0], [0.75, -0.5], [0.5, 0.5]],
                [[-0.5, 0.25], [1.0, 0.0], [0.25, -0.75]],
            ],
            [
                [[0.25, 0.5], [-0.5, 1.0], [0.75, -0.25]],
                [[1.0, 0.0], [-0.25, 0.5], [0.0, 1.0]],
                [[0.5, -0.5], [0.25, 0.75], [-1.0, 0.5]],
            ],
        ],
        dtype="float32",
    )
    cnn = ZeroPaxCNN()
    eager_cnn_out = cnn(x_cnn)
    mean_before_aot = list(cnn.bn.non_trainable_buffers["moving_mean"]().flat_data)
    spec_cnn = TensorSpec(shape=x_cnn.shape, dtype=x_cnn.dtype)
    proven_cnn_res = trace_functionalized_module_to_proven_graph(
        ZERO_PAX_DIALECT_CONTRACT,
        cnn,
        (spec_cnn,),
        name="ZeroPax_CNN_PureCheck",
    )
    assert isinstance(proven_cnn_res, Ok)
    # AoT tracing must never overwrite layer params or buffers with ProxyTensors or mutate eager buffers
    for p_val in cnn.params.values():
        assert not _ops.is_traced_tensor(p_val())
    for b_val in cnn.bn.non_trainable_buffers.values():
        assert not _ops.is_traced_tensor(b_val())
    assert list(cnn.bn.non_trainable_buffers["moving_mean"]().flat_data) == mean_before_aot
    assert eager_cnn_out.shape == ()
    _assert_aot_proven_parity_and_grad("CNN", cnn, x_cnn)

    ids = _ops.asarray([[1, 2, 3], [4, 0, 5]], dtype="int32")
    _assert_aot_proven_parity_and_grad("NanoGPT", ZeroPaxNanoGPT(), ids)
    _assert_aot_proven_parity_and_grad("Gemma4", ZeroPaxGemma4(), ids)
    _assert_aot_proven_parity_and_grad("Qwen3", ZeroPaxQwen3(), ids)


def test_wave4b_paxml_mnist_training_and_aot_differentiable_step() -> None:
    """Verify `paxml` MNIST training convergence via compiler autodiff and AoT `ProvenGraph` + `grad_proven`."""
    img_class_0: list[list[list[float]]] = [
        [[1.0], [1.0], [0.0], [0.0]],
        [[1.0], [1.0], [0.0], [0.0]],
        [[0.0], [0.0], [0.0], [0.0]],
        [[0.0], [0.0], [0.0], [0.0]],
    ]
    img_class_2: list[list[list[float]]] = [
        [[0.0], [0.0], [0.0], [0.0]],
        [[0.0], [0.0], [0.0], [0.0]],
        [[0.0], [0.0], [1.0], [1.0]],
        [[0.0], [0.0], [1.0], [1.0]],
    ]
    records: list[dict[str, NestedSequence]] = [
        {"inputs": img_class_0, "targets": 0},
        {"inputs": img_class_2, "targets": 2},
        {"inputs": img_class_0, "targets": 0},
        {"inputs": img_class_2, "targets": 2},
    ]
    pipeline = PaxGrainDataPipeline(
        records,
        PaxGrainInputConfig(batch_size=2, shuffle=False, num_epochs=4),
    )
    learner_cfg = LearnerConfig(
        optimizer="adamw",
        schedule=ScheduleConfig(kind="constant", learning_rate=0.05),
        clip_gradient_norm_to_value=1.0,
    )
    task_cfg = SingleTaskConfig(
        model=ZeroPaxMnistClassifier(),
        learner=learner_cfg,
        loss_type="cross_entropy",
        seed=42,
    )
    trainer = PaxTrainer(task_cfg, pipeline)

    with eager_ir_audit_scope():
        step_before = get_eager_ir_step_count()
        final_state, history = trainer.train(num_steps=4)
        step_after = get_eager_ir_step_count()

    assert step_after > step_before
    assert final_state.step == 4
    assert len(history) == 4
    assert history[-1].loss < history[0].loss

    # Direct train_step + AoT ProvenGraph & grad_proven over the MNIST training objective
    sample_imgs = _ops.asarray([img_class_0, img_class_2], dtype="float32")
    loss_mod = ZeroPaxMnistLossModule()
    _assert_aot_proven_parity_and_grad("MNIST_CrossEntropy", loss_mod, sample_imgs)

    # Also verify train_step / compute_task_loss under non-eager mode executes without .tolist() crashes
    direct_model = ZeroPaxMnistClassifier()
    mdl_vars = extract_jax_params(
        direct_model,
        sample_inputs=sample_imgs,
        prng_key=jax_random.PRNGKey(19),
    )
    direct_learner = PaxLearner(learner_cfg, layer=direct_model)
    st0 = TrainState(step=0, mdl_vars=mdl_vars, opt_states=direct_learner.init(mdl_vars))
    batch = {
        "inputs": sample_imgs.to_jax(),
        "targets": jnp.asarray([0, 2], dtype="int32"),
    }
    st1, m1 = train_step(direct_model, direct_learner, st0, batch, loss_type="cross_entropy")
    st2, m2 = train_step(direct_model, direct_learner, st1, batch, loss_type="cross_entropy")
    assert m2.loss < m1.loss
    direct_loss = compute_task_loss(
        direct_model(sample_imgs).to_jax(),
        batch["targets"],
        loss_type="cross_entropy",
    )
    assert direct_loss.shape == ()


class _SequenceSublayerBlock(BasePraxisLayer):
    """Composite `BasePraxisLayer` with sequence sublayers, top-level buffers, and callable adapter sublayers.

    Attributes:
        stages: Tuple of child `BasePraxisLayer` stages.
        conv_post: `Conv2D` configured with a custom callable `einsum_tpl` post-op.
    """

    stages: tuple[BatchNorm, Linear] = Field(
        default_factory=lambda: (BatchNorm(dim=2), Linear(input_dims=2, output_dims=2))
    )
    conv_post: Conv2D = Field(
        default_factory=lambda: Conv2D(
            filter_shape=(1, 1, 2, 2),
            einsum_tpl=lambda t: _ops.asarray(t),
        )
    )

    def setup(self) -> None:
        """Pre-register `stages[0]` and a top-level non-trainable buffer to exercise hierarchy edge cases."""
        self.sublayers["pre_bn"] = self.stages[0]
        self.stages[0].parent = self
        self.stages[0].name = "pre_bn"
        self.register_buffer("step_counter", _ops.asarray([1.0], dtype="float32"))

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Run `conv_post`, `BatchNorm`, and `Linear` over `inputs`.

        Args:
            inputs: 4D NHWC tensor of shape `[1, 2, 2, 2]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Projected 4D `Tensor`.
        """
        _ = (args, kwargs)
        c_out = self.conv_post(inputs)
        normed = self.stages[0](c_out)
        return self.stages[1](normed)


def test_wave4b_complete_compiler_ops_and_dialect_branch_coverage() -> None:
    """Exercise all traced/eager compiler op branches, hierarchy buffer lookups, and dialect error paths."""
    # 1. Dtype helpers, eager ProxyTensor detection, manual node_id, and complex multi-axis indexing
    bf16_t = _ops.ones((2,), dtype="bfloat16")
    assert bf16_t.shape == (2,)
    assert _tensor_core._compiler_dtype_to_ir("unrecognized_custom_dt") == _ops.DType.float32

    raw_proxy = ProxyTensor(id="standalone_proxy", shape=(2,), dtype="float32")
    wrapped_proxy_ct = CompilerTensor(
        data=raw_proxy,
        config=CompilerTensorConfig(shape=(2,), dtype=CompilerCoreDType.float32),
    )
    assert _tensor_core._is_traced_call(raw_proxy)
    assert _tensor_core._is_traced_call(wrapped_proxy_ct)
    assert Tensor((1.0,), (1,), node_id="explicit_nid").node_id == "explicit_nid"

    cube = _ops.reshape(_ops.arange(12, dtype="float32"), (2, 2, 3))
    gathered_slice = cube[None, 1, 0:2, [0, 2]]
    assert gathered_slice.shape == (1, 2, 2)

    # 2. Eager ops & reductions edge cases: 3D dot, empty-axis reductions, squeeze, where, gather, rsqrt, patches
    assert _ops.dot(_ops.ones((2, 3, 4)), _ops.ones((2, 4, 2))).shape == (2, 3, 2)
    v_mat = _ops.asarray([[1.0, 4.0], [9.0, 16.0]])
    assert _ops.mean(v_mat, axis=()).shape == (2, 2)
    assert _ops.max(v_mat, axis=()).shape == (2, 2)
    assert _ops.min(v_mat, axis=()).shape == (2, 2)
    assert _ops.rsqrt(v_mat).shape == (2, 2)

    sq_src = _ops.ones((1, 2, 1, 3))
    assert _ops.squeeze(sq_src).shape == (2, 3)
    assert _ops.squeeze(sq_src, axis=0).shape == (2, 1, 3)
    assert _ops.squeeze(sq_src, axis=(0, -2)).shape == (2, 3)
    assert _ops.squeeze(v_mat).shape == (2, 2)

    int_lhs = _ops.asarray([10, 20], dtype="int32")
    assert _ops.where(_ops.asarray([True, False]), int_lhs, 0).dtype == _ops.DType.int32
    assert _ops.gather(v_mat, _ops.asarray([[0, 1], [1, 0]], dtype="int32"), axis=0).shape == (2, 2)
    assert _ops.extract_patches_1d(_ops.ones((1, 5, 2)), out_t=2, window=2, stride=2).shape == (
        1,
        2,
        2,
        2,
    )
    assert _ops.extract_patches_2d(
        _ops.ones((1, 4, 4, 2)),
        out_h=2,
        out_w=2,
        window_h=2,
        window_w=2,
        stride_h=1,
        stride_w=1,
    ).shape == (1, 2, 2, 2, 2, 2)

    # 3. Manual tracing mode: idempotent set_eager_mode(False), reset while tracing, register_graph_input,
    #    traced comparisons/logicals/casts, traced creation/squeeze/gather/reductions/einsum/conv2d, and paxml
    lin_tr = Linear(input_dims=2, output_dims=1, params_init=WeightInit(method="ones", scale=0.5))
    tr_vars = extract_jax_params(lin_tr, sample_inputs=_ops.ones((2, 2)))
    tr_learner = PaxLearner(
        LearnerConfig(
            optimizer="sgd", schedule=ScheduleConfig(kind="constant", learning_rate=0.01)
        ),
        layer=lin_tr,
    )
    tr_state = TrainState(step=0, mdl_vars=tr_vars, opt_states=tr_learner.init(tr_vars))
    tr_batch = {
        "inputs": jnp.ones((2, 2), dtype="float32"),
        "targets": jnp.ones((2, 1), dtype="float32"),
    }

    eager_param_t = _ops.ones((2, 2))
    _ops.reset_active_graph("ManualBranchGraph")
    _ops.set_eager_mode(False)
    try:
        assert _ops.set_eager_mode(False) is False
        restarted = _ops.reset_active_graph("RestartedManualBranchGraph")
        assert restarted.name == "RestartedManualBranchGraph"

        reg1 = _ops.register_graph_input(eager_param_t, name="w")
        reg2 = _ops.register_graph_input(eager_param_t, name="w", metadata={"sharding": "data"})
        reg3 = _ops.register_graph_input(eager_param_t, name="w")
        reg4 = _ops.register_graph_input(reg1, name="w", metadata={"extra": "ok"})
        assert reg1.shape == reg2.shape == reg3.shape == reg4.shape == (2, 2)

        z_like = _ops.zeros_like(reg1)
        o_like = _ops.ones_like(reg1)
        f_bool = _ops.full((2, 2), 1, dtype="bool")
        f_int = _ops.full((2, 2), 3, dtype="int32")
        rev_rng = _ops.arange(4, 0, -1, dtype="float32")
        assert z_like.shape == o_like.shape == f_bool.shape == f_int.shape == (2, 2)
        assert rev_rng.shape == (4,)

        mask_le = reg1 <= o_like
        mask_ne = reg1 != z_like
        mask_and = mask_le & mask_ne
        cast_mask = mask_and.astype("float32")
        assert cast_mask.shape == (2, 2)

        tr_unsq = _ops.expand_dims(reg1, axis=0)
        assert _ops.squeeze(tr_unsq, axis=0).shape == (2, 2)
        assert _ops.gather(reg1, _ops.asarray([[0, 1], [1, 0]], dtype="int32"), axis=0).shape == (
            2,
            2,
        )
        assert _ops.max(reg1).shape == ()
        assert _ops.min(reg1).shape == ()

        # Traced einsum branches: diagonal trace, unreferenced axis drop, 3-operand chain, broadcast operand
        assert _ops.einsum("ii->", reg1).shape == ()
        assert _ops.einsum("ij->i", reg1).shape == (2,)
        assert _ops.einsum("ij,jk,kl->il", reg1, o_like, reg1).shape == (2, 2)
        b_row = _ops.ones((1, 2))
        assert _ops.einsum("ij,ij->ij", b_row, reg1).shape == (2, 2)

        # Traced conv_general_dilated branches: lhs_dilation>1, SAME symmetric pad, VALID, groups>1, NCHW, 1x1 tap
        tr_img = _ops.ones((1, 3, 3, 2))
        tr_ker3 = _ops.ones((3, 3, 2, 2))
        assert _ops.conv_general_dilated(
            tr_img,
            tr_ker3,
            padding="SAME",
            lhs_dilation=(2, 2),
        ).shape == (1, 5, 5, 2)
        assert _ops.conv_general_dilated(tr_img, tr_ker3, padding="VALID").shape == (1, 1, 1, 2)
        assert _ops.conv_general_dilated(
            tr_img,
            tr_ker3,
            padding=((1, 0), (1, 0)),
        ).shape == (1, 2, 2, 2)
        tr_grp_ker = _ops.ones((1, 1, 1, 2))
        assert _ops.conv_general_dilated(
            tr_img,
            tr_grp_ker,
            padding="VALID",
            feature_group_count=2,
        ).shape == (1, 3, 3, 2)
        tr_nchw = _ops.ones((1, 2, 3, 3))
        tr_oihw = _ops.ones((2, 2, 2, 2))
        assert _ops.conv_general_dilated(
            tr_nchw,
            tr_oihw,
            padding="SAME",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        ).shape == (1, 2, 3, 3)

        # Traced buffer update no-op + traced jax_scalar_to_float + traced train_step
        lin_tr.update_buffer("traced_stat", reg1)
        assert "traced_stat" not in lin_tr.non_trainable_buffers
        assert jax_scalar_to_float(jnp.asarray(2.5)) == 0.0
        next_tr_state, tr_metrics = train_step(
            lin_tr,
            tr_learner,
            tr_state,
            tr_batch,
            loss_type="mse",
        )
        assert next_tr_state.step == 1 and tr_metrics.loss == 0.0
    finally:
        _ops.set_eager_mode(True)

    # 4. BasePraxisLayer.get_buffer explicit, shape-mismatch, and ancestor-scope resolution branches
    grand = BasePraxisLayer(name="grand")
    mid = BasePraxisLayer(name="mid", parent=grand)
    leaf = BasePraxisLayer(name="leaf", parent=mid)
    leaf.register_buffer("moving", _ops.ones((2,)))
    mid.non_trainable_buffers["leaf/moving"] = leaf.non_trainable_buffers["moving"]
    grand.register_buffer("mid/leaf/moving", _ops.ones((3,)))
    assert leaf.get_buffer("moving", (3,), explicit=_ops.zeros((3,))).shape == (3,)
    resolved_anc = leaf.get_buffer("moving", (3,))
    assert resolved_anc.shape == (3,)
    fresh_buf = leaf.get_buffer("moving", (4,))
    assert fresh_buf.shape == (4,)

    # 5. TrainState._coerce_state_dict_tree + dialect sequence/hierarchy error & reconstruction branches
    coerced_sd = _coerce_state_dict_tree({"seq": [1, (2, None, "ok")], "bad": _ops.ones((1,))})
    assert isinstance(coerced_sd, dict) and coerced_sd["bad"] is None

    ct_leaf = compiler_array([1.0, 2.0], dtype=CompilerCoreDType.float32)
    seq_mod = PurePaxLayerModule(
        params={"seq": [ct_leaf], "tup": (ct_leaf,)},
        buffers=[ct_leaf],
        forward_fn=lambda p, b, xs: Ok((xs[0], b)),
    )
    seq_fn_res = functionalize_pax_module(seq_mod)
    assert isinstance(seq_fn_res, Ok)
    seq_fn = seq_fn_res.value
    assert isinstance(seq_fn.reconstruct(seq_mod.params, seq_mod.buffers), Ok)
    assert isinstance(
        seq_fn.reconstruct({"seq": [ct_leaf, ct_leaf], "tup": (ct_leaf,)}, [ct_leaf]), Err
    )
    assert isinstance(seq_fn.reconstruct({"seq": [[ct_leaf]], "tup": (ct_leaf,)}, [ct_leaf]), Err)

    seq_block = _SequenceSublayerBlock()
    _ = seq_block(_ops.ones((1, 2, 2, 2)))
    for sub in seq_block.sublayers.values():
        if isinstance(sub, BasePraxisLayer):
            sub.name = None
    blk_fn_res = functionalize_pax_module(seq_block)
    assert isinstance(blk_fn_res, Ok)
    blk_fn = blk_fn_res.value
    # Inject an extra mapping entry in buffers whose key maps to non-BasePraxisLayer callable sublayer
    assert isinstance(
        blk_fn.pure_forward(blk_fn.trainable_params, blk_fn.non_trainable_buffers, ()), Err
    )
    assert isinstance(blk_fn.pure_forward([ct_leaf], blk_fn.non_trainable_buffers, (ct_leaf,)), Err)
    assert isinstance(blk_fn.pure_forward(blk_fn.trainable_params, [ct_leaf], (ct_leaf,)), Err)
    fwd_ok = blk_fn.pure_forward(
        blk_fn.trainable_params,
        blk_fn.non_trainable_buffers,
        (_ops.ones((1, 2, 2, 2)).to_compiler_tensor(),),
    )
    assert isinstance(fwd_ok, Ok)
    assert isinstance(blk_fn.reconstruct([ct_leaf], blk_fn.non_trainable_buffers), Err)
    assert isinstance(blk_fn.reconstruct(blk_fn.trainable_params, [ct_leaf]), Err)
    rec_ok = blk_fn.reconstruct(blk_fn.trainable_params, blk_fn.non_trainable_buffers)
    assert isinstance(rec_ok, Ok)


class _EagerRegisteredCnnGqaModel(BasePraxisLayer):
    """Composite model registering child Praxis layers in `setup()` via `register_sublayer` without warmup calls."""

    def setup(self) -> None:
        """Register `Conv2D`, `BatchNorm(direct_scale=True)`, `Dropout`, `GroupedQueryAttention`, and `Linear`."""
        _ = self.register_sublayer(
            "conv",
            Conv2D(
                filter_shape=(2, 2, 1, 4),
                filter_stride=(1, 1),
                padding="SAME",
                bias=True,
                params_init=WeightInit(method="xavier", seed=3),
            ),
        )
        _ = self.register_sublayer("bn", BatchNorm(dim=4, epsilon=1e-5, direct_scale=True))
        _ = self.register_sublayer("drop", Dropout(keep_prob=0.5))
        _ = self.register_sublayer(
            "gqa",
            GroupedQueryAttention(
                input_dim=4,
                num_heads=2,
                num_kv_heads=1,
                dim_per_head=2,
                use_bias=False,
                use_qk_norm=True,
                qk_norm_epsilon=1e-6,
                qk_direct_scale=True,
                use_rotary_position_emb=True,
                rope_theta=10000.0,
                is_causal=True,
                params_init=WeightInit(method="xavier", seed=5),
            ),
        )
        _ = self.register_sublayer(
            "head",
            Linear(
                input_dims=4,
                output_dims=2,
                params_init=WeightInit(method="xavier", seed=7),
            ),
        )

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Run NHWC conv -> BN -> ReLU -> reshape seq -> causal QK-norm GQA -> head -> scalar mean energy.

        Args:
            inputs: NHWC tensor of shape `[B, 2, 2, 1]`.
            *args: Unused additional positional arguments.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Scalar `Tensor` objective.
        """
        _ = (args, kwargs)
        x = self._to_tensor(inputs)
        conv = self.sublayers["conv"]
        bn = self.sublayers["bn"]
        drop = self.sublayers["drop"]
        gqa = self.sublayers["gqa"]
        head = self.sublayers["head"]
        h = ops.relu(bn(conv(x)))
        h = drop(h)
        seq = ops.reshape(h, (x.shape[0], 4, 4))
        attended = seq + gqa(seq)
        logits = head(attended)
        return ops.mean(logits * logits)


def test_wave4b_get_sublayer_caching_eager_setup_eval_mode_and_hydration() -> None:
    """Verify `get_sublayer` caching, eager `setup()`, `register_sublayer`, `set_eval_mode`, and archive hydration."""
    # 1. Eager setup allocates params, buffers, and sublayers BEFORE any forward pass
    model = _EagerRegisteredCnnGqaModel()
    assert "conv/w" in model.params and "conv/b" in model.params
    assert "bn/gamma" in model.params and "bn/beta" in model.params
    assert "bn/moving_mean" in model.non_trainable_buffers
    assert "bn/moving_variance" in model.non_trainable_buffers
    assert "gqa/w_q" in model.params and "gqa/q_norm/scale" in model.params
    assert "gqa/k_norm/scale" in model.params and "head/w" in model.params

    gqa_sub = model.sublayers["gqa"]
    assert isinstance(gqa_sub, GroupedQueryAttention)
    assert gqa_sub.sublayers["q_norm"] is not gqa_sub.sublayers["k_norm"]

    # Functionalize and trace AoT ProvenGraph + grad_proven BEFORE any eager warmup call!
    fn_before_call = ZERO_PAX_DIALECT_CONTRACT.functionalize_module(model)
    assert isinstance(fn_before_call, Ok)
    sample_img = zero_pax.asarray(
        [
            [[[1.0], [-0.5]], [[0.25], [0.75]]],
            [[[-0.25], [0.5]], [[1.0], [-0.75]]],
        ],
        dtype="float32",
    )
    model.eval()
    _assert_aot_proven_parity_and_grad("EagerSetupHydratedNoWarmup", model, sample_img)

    # 2. Hydrate directly from FrozenTensorArchive (both slash/dot paths and reverse key mapping)
    archive_entries: dict[str, tuple[float, ...]] = {
        "conv_w": tuple(0.125 * float(i + 1) for i in range(16)),
        "conv_b": (0.125, -0.125, 0.25, -0.25),
        "bn_scale": (1.5, 0.75, 1.25, 0.5),
        "bn_bias": (0.125, -0.125, 0.25, -0.25),
        "bn_mean": (0.25, -0.25, 0.5, -0.5),
        "bn_var": (1.25, 0.75, 1.5, 2.0),
        "q_scale": (2.0, 0.5),
        "k_scale": (0.75, 1.75),
        "head_w": tuple(0.25 * float(i + 1) for i in range(8)),
        "top_b": (0.5, -0.5),
    }
    archive = FrozenTensorArchive.from_dict(archive_entries)
    fresh_model = _EagerRegisteredCnnGqaModel()
    fresh_model.register_parameter("top_bias", ops.zeros((2,)))
    _ = fresh_model.get_sublayer("fn_identity", lambda v: v, Identity())
    hydrate_pax_layer_from_archive(
        fresh_model,
        archive,
        {
            "conv/w": "conv_w",
            "conv.b": "conv_b",
            "bn/gamma": "bn_scale",
            "bn.beta": "bn_bias",
            "bn/moving_mean": "bn_mean",
            "bn.moving_variance": "bn_var",
            "gqa/q_norm/scale": "q_scale",
            "gqa.k_norm.scale": "k_scale",
            "head_w": "head/w",
            "top_bias": "top_b",
        },
    )
    assert fresh_model.params["top_bias"]().flat_data == (0.5, -0.5)
    fresh_gqa = fresh_model.sublayers["gqa"]
    assert isinstance(fresh_gqa, GroupedQueryAttention)
    q_norm_before = fresh_gqa.sublayers["q_norm"]
    k_norm_before = fresh_gqa.sublayers["k_norm"]
    assert isinstance(q_norm_before, RmsNorm) and isinstance(k_norm_before, RmsNorm)
    assert q_norm_before.params["scale"]().flat_data == (2.0, 0.5)
    assert k_norm_before.params["scale"]().flat_data == (0.75, 1.75)

    # 3. Recursive eval_mode propagation to BatchNorm and Dropout + get_sublayer caching persistence
    fresh_model.set_eval_mode(True)
    fresh_bn = fresh_model.sublayers["bn"]
    fresh_drop = fresh_model.sublayers["drop"]
    assert isinstance(fresh_bn, BatchNorm) and isinstance(fresh_drop, Dropout)
    assert (fresh_model.eval_mode, fresh_bn.eval_mode, fresh_drop.eval_mode) == (
        True,
        True,
        True,
    )
    out_eval_1 = fresh_model(sample_img)
    out_eval_2 = fresh_model(sample_img)
    zero_chex.assert_trees_all_close(out_eval_1.to_jax(), out_eval_2.to_jax(), rtol=1e-6, atol=1e-6)
    # Hydrated moving_mean and q_norm/k_norm sublayers must NOT be overwritten across calls
    assert fresh_bn.non_trainable_buffers["moving_mean"]().flat_data == (0.25, -0.25, 0.5, -0.5)
    assert fresh_gqa.sublayers["q_norm"] is q_norm_before
    assert fresh_gqa.sublayers["k_norm"] is k_norm_before
    assert q_norm_before.params["scale"]().flat_data == (2.0, 0.5)
    assert k_norm_before.params["scale"]().flat_data == (0.75, 1.75)

    # Dropout in eval_mode ignores explicit binary drop mask (unless dropout_at_eval=True); train() restores training
    drop_x = ops.ones((2, 4)) * 2.0
    drop_mask = ops.asarray([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    zero_chex.assert_trees_all_close(
        fresh_drop(drop_x, mask=drop_mask).to_jax(), drop_x.to_jax(), rtol=1e-6, atol=1e-6
    )
    forced_drop = Dropout(keep_prob=0.5, force_eval_mode=True)
    zero_chex.assert_trees_all_close(
        forced_drop(drop_x, mask=drop_mask).to_jax(), drop_x.to_jax(), rtol=1e-6, atol=1e-6
    )

    fresh_model.train()
    assert (fresh_model.eval_mode, fresh_bn.eval_mode, fresh_drop.eval_mode) == (
        False,
        False,
        False,
    )
    _ = fresh_model(sample_img)
    assert fresh_bn.non_trainable_buffers["moving_mean"]().flat_data != (0.25, -0.25, 0.5, -0.5)
    fresh_model.train(False)
    assert (fresh_model.eval_mode, fresh_bn.eval_mode) == (True, True)

    # 4. Hydration error branches (unknown slot, missing archive key, shape size mismatch) are atomic
    with pytest.raises(ZeroPaxKeyError):
        hydrate_pax_layer_from_archive(fresh_model, archive, {"nonexistent/w": "conv_w"})
    with pytest.raises(ZeroPaxKeyError):
        hydrate_pax_layer_from_archive(fresh_model, archive, {"conv/w": "missing_archive_entry"})
    with pytest.raises(ZeroPaxValueError):
        hydrate_pax_layer_from_archive(fresh_model, archive, {"conv/w": "conv_b"})
    assert fresh_bn.params["gamma"]().flat_data == (1.5, 0.75, 1.25, 0.5)
    # Re-registering an already-propagated child sublayer preserves existing scoped params & buffers
    _ = fresh_model.register_sublayer("bn", fresh_bn)

    # 5. Parent dtype/fprop_dtype/eval_mode inheritance and raw callable caching in get_sublayer
    pre_eval_parent = BasePraxisLayer(name="pre_eval", eval_mode=True)
    eval_inherited_bn = pre_eval_parent.register_sublayer("bn_inh", BatchNorm(dim=2))
    assert (eval_inherited_bn.eval_mode,) == (True,)
    parent_f64 = BasePraxisLayer(
        name="p64",
        dtype="float64",
        fprop_dtype="float32",
        eval_mode=True,
    )
    named_child = parent_f64.register_sublayer("c_slot", Linear(name="explicit_lin"))
    assert named_child.dtype == "float64"
    assert named_child.fprop_dtype == "float32"
    assert (named_child.eval_mode,) == (True,)
    assert named_child.name == "explicit_lin"
    already_set = parent_f64.register_sublayer(
        "c_kept",
        Linear(dtype="float16", fprop_dtype="float16", eval_mode=True),
    )
    assert already_set.dtype == "float16" and already_set.fprop_dtype == "float16"
    cached_fn_1 = parent_f64.get_sublayer("raw_fn", lambda v: v, Identity())
    cached_fn_2 = parent_f64.get_sublayer("raw_fn", lambda v: ops.zeros_like(v), Identity())
    assert cached_fn_1 is cached_fn_2
    assert cached_fn_1(ops.ones((2,))).flat_data == (1.0, 1.0)
    parent_f64.set_eval_mode(False)
    assert (named_child.eval_mode,) == (False,)

    # Shared instantiated template passed twice to get_sublayer clones distinct child instances
    shared_rms_inst = RmsNorm(dim=2)
    gqa_inst_tpl = GroupedQueryAttention(
        input_dim=4,
        num_heads=2,
        num_kv_heads=1,
        dim_per_head=2,
        ln_tpl=shared_rms_inst,
    )
    assert gqa_inst_tpl.sublayers["q_norm"] is not gqa_inst_tpl.sublayers["k_norm"]


def test_wave4b_direct_scale_norms_causal_gqa_public_ops_and_flatten_nested() -> None:
    """Verify `direct_scale` normalizations, causal GQA/DPA, public `zero_pax.ops`, and `_flatten_nested`."""
    # 1. BatchNorm / GroupNorm / RmsNorm direct_scale consistency + eager setup option branches
    x_bn = ops.asarray([[[1.0, 3.0], [3.0, 5.0]], [[5.0, 7.0], [7.0, 9.0]]], dtype="float32")
    bn_direct = BatchNorm(dim=2, epsilon=1e-5, direct_scale=True, eval_mode=True)
    assert bn_direct.params["gamma"]().flat_data == (1.0, 1.0)
    bn_direct.register_parameter("gamma", ops.asarray([2.0, 0.5], dtype="float32"))
    bn_direct.register_parameter("beta", ops.asarray([0.25, -0.25], dtype="float32"))
    bn_direct.register_buffer("moving_mean", ops.asarray([1.0, 3.0], dtype="float32"))
    bn_direct.register_buffer("moving_variance", ops.asarray([4.0, 16.0], dtype="float32"))
    out_bn_direct = bn_direct(x_bn)
    expected_bn = (x_bn - ops.asarray([1.0, 3.0])) * (
        ops.asarray([2.0, 0.5]) / ops.sqrt(ops.asarray([4.0, 16.0]) + 1e-5)
    ) + ops.asarray([0.25, -0.25])
    zero_chex.assert_trees_all_close(
        out_bn_direct.to_jax(), expected_bn.to_jax(), rtol=1e-5, atol=1e-5
    )

    bn_custom_gamma = BatchNorm(dim=2, gamma_init=WeightInit(method="constant", scale=0.25))
    assert bn_custom_gamma.params["gamma"]().flat_data == (0.25, 0.25)

    gn_direct = GroupNorm(dim=4, num_groups=2, epsilon=1e-5, direct_scale=True)
    assert gn_direct.params["scale"]().flat_data == (1.0, 1.0, 1.0, 1.0)
    gn_direct.register_parameter("scale", ops.asarray([2.0, 2.0, 0.5, 0.5], dtype="float32"))
    x_gn = ops.asarray([[[[1.0, 3.0, 2.0, 6.0], [3.0, 5.0, 4.0, 8.0]]]], dtype="float32")
    gn_noscale = GroupNorm(dim=4, num_groups=2, epsilon=1e-5, use_scale=False, use_bias=False)
    assert gn_noscale.params == {}
    base_gn_out = gn_noscale(x_gn)
    zero_chex.assert_trees_all_close(
        gn_direct(x_gn).to_jax(),
        (base_gn_out * ops.asarray([2.0, 2.0, 0.5, 0.5])).to_jax(),
        rtol=1e-5,
        atol=1e-5,
    )

    ln_noscale = LayerNorm(dim=4, use_scale=False, use_bias=False)
    assert ln_noscale.params == {}
    assert LayerNorm().params == {} and RmsNorm().params == {}
    assert DotProductAttention().params == {} and TrainablePositionalEmbedding().params == {}
    rms_true = RmsNorm(dim=2, direct_scale=True)
    rms_false = RmsNorm(dim=2, direct_scale=False)
    assert rms_true.params["scale"]().flat_data == (1.0, 1.0)
    assert rms_false.params["scale"]().flat_data == (0.0, 0.0)
    x_rms = ops.asarray([[3.0, 4.0]], dtype="float32")
    zero_chex.assert_trees_all_close(
        rms_true(x_rms).to_jax(), rms_false(x_rms).to_jax(), rtol=1e-6, atol=1e-6
    )

    # Eager setup option branches on Bias, Conv2D, Embedding, TrainablePositionalEmbedding, DPA, GQA
    b_const = Bias(dims=2, bias_init=0.5)
    b_winit = Bias(dims=2, bias_init=WeightInit(method="ones", scale=1.5))
    assert b_const.params["b"]().flat_data == (0.5, 0.5)
    assert b_winit.params["b"]().flat_data == (1.5, 1.5)
    conv_full = Conv2D(
        filter_shape=(1, 1, 2, 2),
        bias=True,
        weight_norm_tpl=Identity(),
        einsum_tpl=Identity(),
    )
    assert "w" in conv_full.params and "b" in conv_full.params
    assert "weight_norm" in conv_full.sublayers and "einsum" in conv_full.sublayers
    emb_mm = Embedding(num_classes=4, input_dims=2, lookup_style="matmul")
    emb_al = Embedding(
        num_classes=4, input_dims=2, lookup_style="index", array_lookup_tpl=Identity()
    )
    tpe_eager = TrainablePositionalEmbedding(max_seq_length=6, embedding_dims=2)
    assert "einsum" in emb_mm.sublayers and "array_lookup" in emb_al.sublayers
    assert tpe_eager.params["w"]().shape == (6, 2)

    dpa_comb = DotProductAttention(
        input_dim=4,
        hidden_dim=4,
        num_heads=2,
        combine_qkv=True,
        is_causal=True,
        ln_tpl=LayerNorm(dim=2),
        internal_gshard_gaussian_init=True,
        decoding_maybe_shard_projections=True,
    )
    assert "combined_qkv" in dpa_comb.sublayers and "qk_ln" in dpa_comb.sublayers
    gqa_proj_bias = GroupedQueryAttention(
        input_dim=4,
        hidden_dim=4,
        num_heads=2,
        num_kv_heads=1,
        use_bias=True,
        proj_tpl=PaxConfig_gqa_proj(),
    )
    assert "q_proj" in gqa_proj_bias.sublayers and "b_o" in gqa_proj_bias.params
    gqa_proj_nobias = GroupedQueryAttention(
        input_dim=4,
        num_heads=2,
        use_bias=False,
        proj_tpl=PaxConfig_gqa_proj(),
    )
    assert "b_o" not in gqa_proj_nobias.params
    gqa_unconfigured = GroupedQueryAttention(use_qk_norm=True)
    assert gqa_unconfigured.params == {}
    assert gqa_unconfigured(ops.ones((1, 3, 4))).shape == (1, 3, 4)
    gqa_h_only = GroupedQueryAttention(num_heads=2, dim_per_head=2, use_qk_norm=True)
    assert "q_norm" in gqa_h_only.sublayers and "k_norm" in gqa_h_only.sublayers

    # 2. Causal lower-triangular masking & contiguous KV group repetition in GroupedQueryAttention & DPA
    gqa_causal = GroupedQueryAttention(
        input_dim=4,
        num_heads=4,
        num_kv_heads=2,
        dim_per_head=2,
        use_bias=False,
        use_qk_norm=True,
        qk_norm_epsilon=1e-5,
        qk_direct_scale=False,
        is_causal=True,
        params_init=WeightInit(method="xavier", seed=19),
    )
    q_norm_c = gqa_causal.sublayers["q_norm"]
    assert isinstance(q_norm_c, RmsNorm)
    assert q_norm_c.epsilon == 1e-5 and q_norm_c.direct_scale is False
    seq_a = ops.asarray(
        [[[0.2, -0.4, 0.6, 0.1], [0.5, 0.3, -0.2, 0.8], [0.9, -0.7, 0.4, -0.3]]],
        dtype="float32",
    )
    seq_b = ops.asarray(
        [[[0.2, -0.4, 0.6, 0.1], [0.5, 0.3, -0.2, 0.8], [-5.0, 9.0, -3.0, 7.0]]],
        dtype="float32",
    )
    out_ca = gqa_causal(seq_a)
    out_cb = gqa_causal(seq_b)
    # Causal invariance: modifying token index 2 cannot alter outputs at positions 0 or 1
    zero_chex.assert_trees_all_close(
        out_ca[:, :2, :].to_jax(), out_cb[:, :2, :].to_jax(), rtol=1e-6, atol=1e-6
    )
    assert out_ca[:, 2, :].flat_data != out_cb[:, 2, :].flat_data
    dpa_out_a = dpa_comb(seq_a)
    dpa_out_b = dpa_comb(seq_b)
    zero_chex.assert_trees_all_close(
        dpa_out_a[:, :2, :].to_jax(), dpa_out_b[:, :2, :].to_jax(), rtol=1e-6, atol=1e-6
    )

    class _CausalDpaObjective(BasePraxisLayer):
        """Scalar wrapper over causal `DotProductAttention` for AoT `ProvenGraph` parity verification."""

        def setup(self) -> None:
            """Register causal `DotProductAttention` sublayer."""
            _ = self.register_sublayer(
                "attn",
                DotProductAttention(
                    input_dim=4,
                    hidden_dim=4,
                    num_heads=2,
                    is_causal=True,
                    decode_cache=False,
                    params_init=WeightInit(method="xavier", seed=23),
                ),
            )

        def __call__(
            self,
            inputs: TensorOrScalar,
            *args: TensorOrScalar,
            **kwargs: TensorOrScalar,
        ) -> Tensor:
            """Return mean squared causal attention output.

            Args:
                inputs: Sequence tensor `[B, T, 4]`.
                *args: Unused positional args.
                **kwargs: Unused keyword args.

            Returns:
                Scalar `Tensor` objective.
            """
            _ = (args, kwargs)
            y = self.sublayers["attn"](inputs)
            return ops.mean(y * y)

    _assert_aot_proven_parity_and_grad("CausalDPA", _CausalDpaObjective(), seq_a)

    # 3. Public `zero_pax.ops` and `zero_pax.asarray` + `_flatten_nested` JaxArray/ProxyTensor fix
    assert "ops" in zero_pax.EXPORTED_NAMES and "asarray" in zero_pax.EXPORTED_NAMES
    v_in = zero_pax.asarray([-1.0, 0.0, 2.0], dtype="float32")
    assert ops.relu(v_in).flat_data == (0.0, 0.0, 2.0)
    zero_chex.assert_trees_all_close(
        ops.silu(v_in).to_jax(), ops.swish(v_in).to_jax(), rtol=1e-6, atol=1e-6
    )
    assert ops.sigmoid(0.0).flat_data == (0.5,)
    assert ops.gelu(v_in, approximate=True).shape == (3,)
    assert ops.gelu(v_in, approximate=False).shape == (3,)
    sm = ops.softmax(ops.asarray([[1.0, 2.0, 3.0]], dtype="float32"), axis=-1)
    lsm = ops.log_softmax(ops.asarray([[1.0, 2.0, 3.0]], dtype="float32"), axis=-1)
    zero_chex.assert_trees_all_close(ops.log(sm).to_jax(), lsm.to_jax(), rtol=1e-5, atol=1e-5)
    assert ops.stack([v_in, v_in], axis=0).shape == (2, 3)
    assert ops.stack([v_in, v_in], axis=-1).shape == (3, 2)

    jax_a = jnp.asarray([1.5, -2.5], dtype=jnp.float32)
    jax_b = jnp.asarray([3.5, 4.5], dtype=jnp.float32)
    flat_jb, shape_jb = _tensor_core._flatten_nested([jax_a, jax_b])
    assert flat_jb == (1.5, -2.5, 3.5, 4.5) and shape_jb == (2, 2)
    flat_ct, shape_ct = _tensor_core._flatten_nested([jax_a._tensor, jax_b._tensor])
    assert flat_ct == (1.5, -2.5, 3.5, 4.5) and shape_ct == (2, 2)

    stacked_eager = zero_pax.asarray([jax_a, jax_b])
    assert stacked_eager._cached_flat is None
    assert stacked_eager.shape == (2, 2)
    assert stacked_eager.flat_data == (1.5, -2.5, 3.5, 4.5)
    nested_stacked = zero_pax.asarray([[jax_a], [jax_b]])
    assert nested_stacked.shape == (2, 1, 2)
    promoted_seq = zero_pax.asarray([jnp.asarray([1, 2], dtype=jnp.int32), jax_b], dtype="float64")
    assert promoted_seq.dtype == ops.DType.float64 and promoted_seq.shape == (2, 2)
    promoted_auto = zero_pax.asarray([jnp.asarray([1, 2], dtype=jnp.int32), jax_b])
    assert promoted_auto.dtype == ops.DType.float32

    # Symbolic ProxyTensor sequence in asarray() stacks via Unsqueeze + Concatenate; _flatten_nested rejects ProxyTensor
    proxy_0 = ProxyTensor(id="p0", shape=(2,), dtype="float32")
    proxy_1 = ProxyTensor(id="p1", shape=(2,), dtype="float32")
    with pytest.raises(ZeroPaxValueError):
        _ = _tensor_core._flatten_nested([proxy_0, proxy_1])
    _ops.reset_active_graph("ProxyStackGraph")
    _ops.set_eager_mode(False)
    try:
        tr_t0 = _ops.register_graph_input(ops.ones((2,)), name="s0")
        tr_t1 = _ops.register_graph_input(ops.zeros((2,)), name="s1")
        tr_stacked = zero_pax.asarray([tr_t0, tr_t1])
        assert tr_stacked.shape == (2, 2) and tr_stacked.node_id is not None
    finally:
        _ops.set_eager_mode(True)


def PaxConfig_gqa_proj() -> LayerTpl:
    """Build a `PaxConfig` template for `AttentionProjection` used in GQA `proj_tpl` tests.

    Returns:
        Configured `PaxConfig[AttentionProjection]` template.
    """
    from zero_pax.types import PaxConfig

    return PaxConfig(
        cls=AttentionProjection,
        params={"input_dim": 4, "num_heads": 2, "dim_per_head": 2, "use_bias": False},
    )
