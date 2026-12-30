import os
from importlib.util import find_spec

import pytest
import torch

if find_spec("diffusers.models.transformers.transformer_minimax_h3") is None:
    if os.getenv("COLOSSALAI_TEST_ATTENTION_BACKEND") in ("fa3", "all"):
        raise ImportError("MiniMax-H3 FA3 acceptance requires diffusers 0.40.0")
    pytest.skip("MiniMax-H3 requires a Diffusers build with the H3 backbone", allow_module_level=True)

from diffusers import MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AttnProcessor

from colossalai.booster import Booster
from colossalai.interface import OptimizerWrapper
from colossalai.lazy import LazyInitContext
from colossalai.nn.optimizer import HybridAdam
from colossalai.shardformer.policies.auto_policy import get_autopolicy
from colossalai.shardformer.policies.minimax_h3 import H3AttentionProcessor, MiniMaxH3Policy
from colossalai.testing import spawn
from examples.images.minimax_h3.train import apply_policy, build_model, fsdp_plugin
from examples.images.minimax_h3.training import training_batch
from tests.kit.model_zoo.diffusers.minimax_h3 import benchmark_batch, packed_tokens, reference, tiny_batch, tiny_model
from tests.kit.numerics.acceptance import CONFIGS
from tests.kit.numerics.scenarios._distributed import worker_process_group


@pytest.mark.parametrize("logit_normal", [False, True])
def test_packed_flow(logit_normal):
    # Construct patches and the stereo layout independently of the Diffusers helpers.
    video = torch.arange(32.0).reshape(1, 2, 1, 4, 4)
    audio = torch.arange(6.0).reshape(1, 2, 1, 3)
    text = torch.ones(1, 3, 4)
    rng = torch.Generator().manual_seed(41)
    options = {"logit_normal": True, "video_shift": 3.0} if logit_normal else {}
    batch = training_batch(video, audio, text, (1, 2, 2), torch.Generator().manual_seed(41), **options)
    tv, ta = torch.randn(2, generator=rng).sigmoid() if logit_normal else torch.rand(2, generator=rng)
    if logit_normal:
        tv = tv / (tv + 3 * (1 - tv))
    times = batch["timestep"][batch["timestep_indices"]]
    torch.testing.assert_close(times, torch.stack([tv] * 3 + [ta] * 2 + [tv] * 4))
    patches = [video[:, :, :, i : i + 2, j : j + 2].flatten(1) for i in (0, 2) for j in (0, 2)]
    for name, key, t, clean in [
        ("video", "hidden_states", tv, torch.stack(patches, dim=1)),
        ("audio", "audio_hidden_states", ta, audio.reshape(1, 2, 3)),
    ]:
        noise = torch.randn(clean.shape, generator=rng)
        torch.testing.assert_close(batch[key], t * clean + (1 - t) * noise)
        torch.testing.assert_close(batch[f"{name}_target"], clean - noise)


def test_modality_weighting():
    # Replace the targets by known residuals. Different row counts must not bias either head.
    model, batch = tiny_model(), tiny_batch()
    with torch.no_grad():
        initial = model(**batch)
    assert initial["video"].numel() != initial["audio"].numel()
    batch["video_target"] = initial["video"] - 2
    batch["audio_target"] = initial["audio"] + 3
    outputs = model(**batch)
    torch.testing.assert_close(outputs["loss"], torch.tensor(6.5))
    for name, residual in [("video", 2.0), ("audio", -3.0)]:
        pred = outputs[name]
        grad = torch.autograd.grad(outputs["loss"], pred, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.full_like(pred, residual / pred.numel()))


def test_benchmark_counts_actual_layout():
    model = tiny_model()
    assert packed_tokens(benchmark_batch(model, 2, 17, None)) == 34
    with pytest.raises(ValueError, match="17 tokens"):
        benchmark_batch(model, 2, 3200, None)


def test_training_step_and_diffusers_reload(tmp_path):
    torch.manual_seed(41)
    model, native = tiny_model(), reference()
    native.load_state_dict(model.state_dict())
    inputs = tiny_batch()
    assert isinstance(get_autopolicy(model), MiniMaxH3Policy)
    assert isinstance(get_autopolicy(MiniMaxH3Transformer3DModel.from_config(model.config)), MiniMaxH3Policy)
    model = apply_policy(model)
    assert isinstance(model.transformer_blocks[0].attn.processor, MiniMaxH3AttnProcessor)
    model = apply_policy(model, "sdpa")
    processor = model.transformer_blocks[0].attn.processor
    assert isinstance(processor, H3AttentionProcessor) and processor.backend == "sdpa"
    model.enable_gradient_checkpointing()
    actual, expected = model(**inputs), native(**inputs)
    torch.testing.assert_close(actual, expected)
    actual["loss"].backward()
    expected["loss"].backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, native.get_parameter(name).grad)
    torch.optim.AdamW(model.parameters()).step()
    model.save_pretrained(tmp_path)
    reloaded = MiniMaxH3Transformer3DModel.from_pretrained(tmp_path)
    training = build_model(tmp_path, tiny=False, rank=0).to("cpu")
    torch.testing.assert_close(training.state_dict(), model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(training(**inputs), model(**inputs))
    model.eval()
    actual = model(**inputs)
    expected = reloaded(**{k: v for k, v in inputs.items() if not k.endswith("_target")})
    torch.testing.assert_close(actual["video"], expected.sample)
    torch.testing.assert_close(actual["audio"], expected.audio_sample)


@pytest.mark.skipif(
    os.getenv("COLOSSALAI_TEST_ATTENTION_BACKEND") not in ("fa3", "all"),
    reason="requires a GPU with FlashAttention 3 installed",
)
def test_gpu_h3_fa3_forward_backward():
    from flash_attn_3 import flash_attn_interface

    from tests.kit.numerics.scenarios.independent_impl import check_fwd_bwd

    torch.manual_seed(41)
    backbone = tiny_model().cuda()
    native = reference().cuda()
    native.load_state_dict(backbone.state_dict())
    rotary = native.rope(tiny_batch()["position_ids"].cuda())
    backbone = apply_policy(backbone, "fa3")
    report = check_fwd_bwd(
        backbone.transformer_blocks[0].attn,
        native.transformer_blocks[0].attn,
        dict(hidden_states=torch.randn(1, rotary[0].shape[0], 32, device="cuda"), rotary_emb=rotary),
        torch.bfloat16,
        expect_calls=[(flash_attn_interface, "flash_attn_func")],
    )
    report.assert_pass()


def _check_fsdp_precision():
    # Consecutive coordinates above 256 collapse when an outer wrapper casts positions to BF16.
    model, native = tiny_model(), reference()
    native.load_state_dict(model.state_dict())
    native.cuda()
    for layer in (native.context_embedder, native.token_refiner, *native.transformer_blocks, native.norm_out):
        layer.bfloat16()
    inputs = {k: v.cuda() for k, v in tiny_batch().items()}
    inputs["position_ids"][:2, 0] = torch.tensor([256, 257], device="cuda")
    expected = native(**inputs)
    model = apply_policy(model)
    model.enable_gradient_checkpointing()
    booster = Booster(plugin=fsdp_plugin(model))
    wrapped, *_ = booster.boost(model)
    optimizer = OptimizerWrapper(torch.optim.AdamW(wrapped.parameters()))
    outputs = wrapped(**inputs)
    torch.testing.assert_close(outputs, expected)
    booster.backward(outputs["loss"], optimizer)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapped.parameters())
    optimizer.step()


def _booster_step(rank, world_size, port, recipe):
    with worker_process_group(rank, world_size, port):
        if recipe == "h3_fsdp":
            return _check_fsdp_precision()
        with LazyInitContext(default_device=torch.device("cuda", rank)):
            model = tiny_model()
        LazyInitContext.materialize(model)
        model.enable_gradient_checkpointing()
        config = CONFIGS[recipe]
        booster = Booster(plugin=config.plugin_fn(), mixed_precision=config.mixed_precision)
        optimizer_cls = HybridAdam if recipe == "gemini_bf16" else torch.optim.AdamW
        model, optimizer, *_ = booster.boost(model, optimizer_cls(model.parameters(), lr=1e-3))
        inputs = {k: v.cuda() for k, v in tiny_batch().items()}
        loss = model(**inputs)["loss"]
        booster.backward(loss, optimizer)
        optimizer.step()
        optimizer.zero_grad()
        updated = model(**inputs)["loss"]
        assert torch.isfinite(updated) and not torch.equal(loss.detach(), updated.detach())


@pytest.mark.parametrize("recipe", ["ddp_bf16", "zero1_bf16", "zero2_bf16", "gemini_bf16", "fsdp_bf16", "h3_fsdp"])
@pytest.mark.parametrize("world_size", [1, 2])
def test_booster_training_step(recipe, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} GPUs")
    spawn(_booster_step, world_size, recipe=recipe)


@pytest.mark.parametrize("micro_batch", [1, 2])
@pytest.mark.parametrize(
    "size, seq_len, rows, parameters",
    [
        ("tiny", 17, (3, 6, 8), 42_984),
        ("33b", 5912, (170, 414, 5328), 33_122_992_896),
    ],
)
def test_h3_benchmark_flops(size, seq_len, rows, parameters, micro_batch):
    from tests.kit.benchmark.metrics.compute import count_flops
    from tests.kit.model_zoo.diffusers.minimax_h3 import benchmark

    with torch.device("meta"):
        model = benchmark.build(size)
    assert sum(p.numel() for p in model.parameters()) == parameters
    batch = benchmark.batch_fn(model, micro_batch, seq_len, torch.Generator().manual_seed(0))
    assert tuple(batch[name + "_indices"].numel() for name in ("text", "audio", "video")) == rows
    assert batch["timestep"].numel() == 2
    assert benchmark.tokens_fn(batch) == micro_batch * seq_len
    info = count_flops(benchmark, size, seq_len, micro_batch)
    assert info["unseen_masks"] == 0
    assert info["per_token"] == pytest.approx(benchmark.flops_fn(model, seq_len, micro_batch), rel=1e-6)


def test_h3_benchmark_configuration():
    from tests.kit.benchmark.config.setup import Setup

    for config in ("h3_fsdp_bf16", "h3_pytorch_fsdp2_bf16"):
        Setup("diffusers_minimax_h3", "33b", config, 5912, 1)
        with pytest.raises(ValueError, match="MiniMax-H3 33B"):
            Setup("other", "33b", config, 5912, 1)
    with pytest.raises(ValueError, match="MiniMax-H3 33B"):
        Setup("diffusers_minimax_h3", "33b", "fsdp_bf16", 5912, 1)
