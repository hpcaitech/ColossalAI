"""Qwen3.5 TP=1 policy, text-only training and actual fused-kernel coverage."""

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers

from colossalai.lazy import LazyInitContext
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.layer import FusedGatedDeltaNet
from tests.kit.model_zoo.transformers.qwen3_5 import tiny_qwen3_5_condgen_shape
from tests.kit.model_zoo.transformers.qwen3_5_fused import (
    FUSED_ENTRIES_ENABLED,
    build_model,
    causal_labels,
    data_gen,
    token_count,
    token_loss,
)
from tests.kit.numerics.acceptance import format_report, run_acceptance

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen3_5ForCausalLM"), reason="Qwen3.5 requires transformers v5"
)
cuda_gdn = pytest.mark.skipif(
    not torch.cuda.is_available() or not FUSED_ENTRIES_ENABLED,
    reason="Qwen3.5 GDN training requires CUDA, FLA 0.6.0 and TRITON_F32_DEFAULT=ieee before pytest",
)


def _fused_sharder(**kwargs):
    return ShardFormer(ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_gdn": True}, **kwargs))


def test_policy_opt_in_and_reapplication():
    # Check the structure on CPU without loading CUDA kernels or requiring FLA.
    model = tiny_qwen3_5_condgen_shape("r3_untied")
    model.config.use_cache = model.config.text_config.use_cache = True
    original = {name: id(p) for name, p in model.named_parameters()}
    with patch("colossalai.shardformer.layer.gated_delta_net._load_fla_kernel") as loader:
        model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
        loader.assert_not_called()
        assert model.config.text_config.use_cache
        assert all(p.requires_grad for p in model.model.visual.parameters())

        sharder = _fused_sharder()
        model, _ = sharder.optimize(model)
        assert not model.config.use_cache and not model.config.text_config.use_cache
        assert not any(p.requires_grad for p in model.model.visual.parameters())
        assert all(p.requires_grad for p in model.model.language_model.parameters())
        assert original == {name: id(p) for name, p in model.named_parameters()}
        layers = [m for m in model.modules() if isinstance(m, FusedGatedDeltaNet)]
        assert len(layers) == model.config.text_config.layer_types.count("linear_attention") > 0
        assert all(m.num_v_heads == 3 * m.num_k_heads for m in layers)
        model, _ = sharder.optimize(model)
        assert layers == [m for m in model.modules() if isinstance(m, FusedGatedDeltaNet)]
        layers[0].force_fp32_core = False
        with pytest.raises(ValueError, match="incompatible"):
            sharder.optimize(model)


def test_missing_fla_keeps_native_model_trainable():
    model = tiny_qwen3_5_condgen_shape("r2_untied")
    model.config.use_cache = model.config.text_config.use_cache = True
    with patch("colossalai.shardformer.layer.gated_delta_net._load_fla_kernel", side_effect=ImportError("missing FLA")):
        with pytest.raises(ImportError, match="missing FLA"):
            _fused_sharder().optimize(model)
    assert model.config.use_cache and model.config.text_config.use_cache
    assert all(p.requires_grad for p in model.model.visual.parameters())
    assert not any(isinstance(m, FusedGatedDeltaNet) for m in model.modules())


def test_reject_unsupported_inputs_and_configuration():
    with patch("colossalai.shardformer.layer.gated_delta_net._load_fla_kernel"):
        model = build_model(conditional=True, fused=True)
    batch = data_gen()
    for extra in ({"use_cache": True}, {"pixel_values": torch.zeros(1)}, {"cu_seq_lens_q": torch.tensor([0, 65])}):
        with pytest.raises(NotImplementedError):
            model(**batch, **extra)
    with pytest.raises(NotImplementedError, match="native Qwen3.5 kernels"):
        _fused_sharder(enable_flash_attention=True).optimize(build_model())
    with pytest.raises(TypeError, match="fused_gdn"):
        ShardFormer(ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_gdn": "false"})).optimize(model)


def test_causal_loss_ignores_padding_prediction_positions():
    ids = torch.tensor([[0, 0, 7, 8, 9], [7, 8, 9, 0, 0]])
    mask = ids.ne(0)
    labels = causal_labels(ids, mask)
    batch = {"labels": labels}
    logits = torch.randn(2, 5, 16, requires_grad=True)
    loss = token_loss(SimpleNamespace(logits=logits), batch)
    # Each padded row must have exactly the two targets of its unpadded [7, 8, 9].
    prediction_logits = torch.stack([logits[0, 2], logits[0, 3], logits[1, 0], logits[1, 1]])
    expected = torch.nn.functional.cross_entropy(
        prediction_logits,
        torch.tensor([8, 9, 8, 9]),
        reduction="sum",
    )
    torch.testing.assert_close(loss, expected)
    assert token_count(batch) == 4
    loss.backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0
    assert torch.count_nonzero(logits.grad[0, 2:4]) > 0


@cuda_gdn
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="DP alignment requires two GPUs")
@pytest.mark.parametrize("config", ["ddp_fp16", "gemini_fp16"])
def test_fp16_token_weighted_padding(config):
    _assert_alignment("transformers_qwen3_5_2b_tiny_fused", config, "data_parallel_tokens")


@cuda_gdn
@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_text_policy(conditional, checkpoint, dtype):
    torch.manual_seed(42)
    model = build_model(conditional=conditional).cuda().to(dtype).train()
    original = {name: id(p) for name, p in model.named_parameters()}
    model, _ = _fused_sharder().optimize(model)
    assert original == {name: id(p) for name, p in model.named_parameters()}
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert sum(isinstance(m, FusedGatedDeltaNet) for m in model.modules()) == 3
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vision_before = {}
    if conditional:
        vision_before = {n: p.detach().clone() for n, p in model.model.visual.named_parameters()}
        assert not any(p.requires_grad for p in model.model.visual.parameters())
        model.model.visual.register_forward_pre_hook(lambda *args: pytest.fail("text path called vision tower"))
    batch = {k: v.cuda() for k, v in data_gen().items()}
    intra = importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd")
    backward = (importlib.import_module("colossalai.shardformer.layer._gated_delta_net_fp32"), "stable_chunk_bwd_dqkwg")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    before = model.lm_head.weight.detach().clone()
    forward = (intra, "chunk_scaled_dot_kkt_fwd")
    if dtype == torch.bfloat16:
        aligned = importlib.import_module("colossalai.shardformer.layer._gated_delta_net_fp16")
        forward, backward = (aligned._block_scores_kernel, "run"), (aligned._block_scores_bwd_kernel, "run")
    with (
        patch.object(forward[0], forward[1], wraps=getattr(*forward)) as fwd,
        patch.object(backward[0], backward[1], wraps=getattr(*backward)) as bwd,
    ):
        result = model(**batch)
        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert fwd.call_count >= 3 and bwd.call_count >= 3
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    optimizer.step()
    assert not torch.equal(before, model.lm_head.weight)
    if conditional:
        assert all(
            torch.equal(vision_before[n], p) and p.grad is None for n, p in model.model.visual.named_parameters()
        )


@cuda_gdn
def test_lazy_init():
    with LazyInitContext(default_device=torch.device("cuda")):
        model = build_model(conditional=True)
    model, _ = _fused_sharder().optimize(model)
    output = model(**{k: v.cuda() for k, v in data_gen().items()})
    output.loss.backward()
    assert torch.isfinite(output.loss)


@cuda_gdn
def test_stable_backward_with_colo_tensor():
    from colossalai.shardformer.layer import fused_gated_delta_rule
    from colossalai.tensor.colo_tensor import ColoTensor

    torch.manual_seed(123)
    shape = (1, 17, 2, 64)
    values = [torch.randn(shape, device="cuda") for _ in range(3)]
    values += [-torch.rand(shape[:3], device="cuda"), torch.rand(shape[:3], device="cuda")]
    upstream = torch.randn(shape, device="cuda")
    gradients = []
    for subclass in (False, True):
        leaves = [value.detach().clone().requires_grad_() for value in values]
        inputs = [x.as_subclass(ColoTensor) for x in leaves] if subclass else leaves
        output = fused_gated_delta_rule(*inputs)
        gradients.append(torch.autograd.grad((output * upstream).sum(), leaves))
    for plain, colo in zip(*gradients):
        torch.testing.assert_close(colo, plain, rtol=1e-6, atol=1e-8)


@cuda_gdn
@pytest.mark.parametrize("length,dim", [(1, 32), (17, 64), (65, 128)])
def test_fp32_core_with_bf16_quantized_inputs(length, dim):
    from colossalai.shardformer.layer import fused_gated_delta_rule
    from tests.kit.model_zoo.transformers.qwen3_5_reference import recurrence
    from tests.kit.numerics.capture.utils import full_precision_matmul

    torch.manual_seed(101 + length)
    shape = (2, length, 2, dim)
    values = [torch.randn(shape, device="cuda").bfloat16().float() for _ in range(3)]
    values.extend([-torch.rand(shape[:-1], device="cuda"), torch.rand(shape[:-1], device="cuda").bfloat16().float()])
    upstream = torch.randn_like(values[0])

    def evaluate(reference):
        inputs = [(x.double() if reference else x).detach().requires_grad_() for x in values]
        out = recurrence(*inputs) if reference else fused_gated_delta_rule(*inputs)
        return (out, *torch.autograd.grad(out, inputs, upstream.to(out)))

    with full_precision_matmul():
        actual, expected = evaluate(False), evaluate(True)
    for x, target in zip(actual, expected):
        torch.testing.assert_close(x.double(), target, rtol=3e-5, atol=1e-5)
    assert torch.count_nonzero(actual[4][:, 0]) == 0


def _assert_alignment(entry, config, check="independent_impl"):
    # Use the same reference, loss scale and process-group cleanup as the shared L2 runner.
    report = run_acceptance(entry, configs=[config], checks=[check], steps=3)
    assert report["summary"]["passed"] == 1, format_report(report)


@cuda_gdn
@pytest.mark.parametrize(
    "entry",
    [
        "transformers_qwen3_5_0_8b_tiny_conditional_fused",
        "transformers_qwen3_5_2b_tiny_fused",
    ],
)
@pytest.mark.parametrize("config", ["ddp_fp16", "gemini_fp16"])
def test_fp16_training_alignment(config, entry):
    _assert_alignment(entry, config)


@cuda_gdn
@pytest.mark.parametrize(
    "config",
    [
        "ddp_bf16",
        "zero1_bf16",
        "zero2_bf16",
        "zero2_bf16_offload",
        "shardformer_bf16",
        "gemini_bf16",
        "fsdp_bf16",
    ],
)
def test_bf16_training_alignment(config):
    _assert_alignment("transformers_qwen3_5_2b_tiny_fused", config)


@cuda_gdn
def test_bf16_untied_three_value_heads_per_key():
    # A third AdamW step exposes gate-gradient rounding that the first forward misses.
    _assert_alignment("transformers_qwen3_5_27b_tiny_conditional_fused", "shardformer_bf16")
