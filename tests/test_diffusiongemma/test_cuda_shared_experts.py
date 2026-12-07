"""DiffusionGemma shared grouped experts against native HF on allocated CUDA."""

import copy
from unittest.mock import patch

import pytest
import torch

from colossalai.shardformer.modeling.diffusion_gemma import parameter_aliases
from colossalai.shardformer.modeling.gemma4 import Gemma4GroupedExperts
from tests.kit.model_zoo.transformers.diffusion_gemma import diffusiongemma_candidate
from tests.kit.numerics.scenarios.independent_impl import check_fwd_bwd
from tests.test_diffusiongemma.reference import tiny_diffusiongemma, training_batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("empty_experts", [False, True])
def test_diffusiongemma_shared_expert_forward_backward(dtype, empty_experts):
    torch.manual_seed(42)
    # The reference remains the original HF DiffusionGemma class and eager
    # implementation. Only the candidate is adapted to the shared GEMM path.
    reference = tiny_diffusiongemma().model.encoder.language_model.layers[0].experts.cuda()
    assert reference.__class__.__name__ == "DiffusionGemmaTextExperts"
    candidate = Gemma4GroupedExperts.from_native_module(copy.deepcopy(reference))
    tokens = 19
    active_experts = 2 if empty_experts else 8
    ids = torch.arange(tokens, device="cuda") % active_experts
    indices = torch.stack((ids, (ids + 1) % active_experts), dim=-1)
    weights = torch.rand(tokens, 2, device="cuda")
    weights /= weights.sum(dim=-1, keepdim=True)
    inputs = dict(
        hidden_states=torch.randn(tokens, reference.hidden_dim, device="cuda"),
        top_k_index=indices,
        top_k_weights=weights,
    )
    report = check_fwd_bwd(candidate, reference, inputs, dtype, expect_calls=((torch, "_grouped_mm"),))
    assert report.passed, report


def test_diffusiongemma_shared_model_three_checkpointed_bfloat16_steps():
    torch.manual_seed(17)
    model = diffusiongemma_candidate()
    aliases = parameter_aliases(model)
    model.cuda()
    assert parameter_aliases(model) == aliases
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.backbone.is_gradient_checkpointing
    for encoder, decoder in zip(
        model.backbone.model.encoder.language_model.layers, model.backbone.model.decoder.layers
    ):
        assert isinstance(encoder.experts, Gemma4GroupedExperts)
        assert isinstance(decoder.experts, Gemma4GroupedExperts)
        assert encoder.experts.gate_up_proj is decoder.experts.gate_up_proj
        assert encoder.experts.down_proj is decoder.experts.down_proj
    batch = {name: value.cuda() for name, value in training_batch().items()}
    batch["canvas_mask"][1, 2:] = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    with patch.object(torch, "_grouped_mm", wraps=torch._grouped_mm) as mock_grouped_calls:
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch)
            for name in ("loss", "decoder_loss", "encoder_loss", "logits", "encoder_logits"):
                assert torch.isfinite(output[name]).all(), name
            assert not output["first_pass_logits"].requires_grad
            output["loss"].backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
                else:
                    assert parameter.grad is None, name
            optimizer.step()
            assert parameter_aliases(model) == aliases
            assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
        # Each step runs the encoder plus two decoder passes. Requiring more
        # than those three passes also checks actual checkpoint recomputation.
        assert mock_grouped_calls.call_count >= 3 * 6 * 2 * 4
    for pattern in (
        "router.proj",
        "router.scale",
        "router.per_expert_scale",
        "experts.gate_up_proj",
        "experts.down_proj",
        "mlp.",
        "self_conditioning",
    ):
        assert any(
            pattern in name and not torch.equal(parameter, before[name]) for name, parameter in model.named_parameters()
        ), pattern
    assert all(
        torch.equal(parameter, before[name])
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    )
