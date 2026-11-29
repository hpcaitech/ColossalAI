"""Shared 2A2/2C3 reuse, preserving DiffusionGemma encoder/decoder aliases."""

import copy

import pytest
import torch

from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.modeling.diffusion_gemma import parameter_aliases, replace_diffusion_gemma_experts
from colossalai.shardformer.modeling.gemma4 import Gemma4GroupedExperts
from tests.kit.model_zoo import model_zoo
from tests.kit.model_zoo.transformers.diffusion_gemma import diffusiongemma_data, diffusiongemma_reference
from tests.kit.numerics.capture.training import prepare

ENTRY = "transformers_diffusiongemma_for_block_diffusion"


def test_shared_experts_preserve_aliases_optimizer_and_native_keys():
    model = diffusiongemma_reference()
    parameters = dict(model.named_parameters())
    keys = tuple(model.state_dict())
    aliases = parameter_aliases(model)
    optimizer = torch.optim.AdamW(model.parameters())
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
    assert tuple(model.state_dict()) == keys
    assert parameter_aliases(model) == aliases
    assert all(parameter is dict(model.named_parameters())[name] for name, parameter in parameters.items())
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {id(p) for p in model.parameters()}
    for branch in (model.backbone.model.encoder.language_model, model.backbone.model.decoder):
        assert all(isinstance(layer.experts, Gemma4GroupedExperts) for layer in branch.layers)
        assert all(layer.experts.dispatcher.ep_size == 1 for layer in branch.layers)
    # Reapplying the policy is idempotent, including shared module identities.
    modules = {name: id(module) for name, module in model.named_modules()}
    replace_diffusion_gemma_experts(model)
    assert modules == {name: id(module) for name, module in model.named_modules()}


@pytest.mark.parametrize("checkpoint", [False, True])
def test_shared_cpu_reference_gradients_and_updates(checkpoint):
    torch.manual_seed(17)
    reference = diffusiongemma_reference().double()
    candidate = replace_diffusion_gemma_experts(copy.deepcopy(reference))
    if checkpoint:
        candidate.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = diffusiongemma_data()
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-3) for model in (reference, candidate)]
    aliases = parameter_aliases(reference)
    for _ in range(3):
        outputs = []
        for model, optimizer in zip((reference, candidate), optimizers):
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output["loss"].backward()
            outputs.append(output)
        for name in ("logits", "encoder_logits", "loss"):
            torch.testing.assert_close(outputs[1][name], outputs[0][name], rtol=0, atol=0)
        for (name, expected), (actual_name, actual) in zip(reference.named_parameters(), candidate.named_parameters()):
            assert actual_name == name
            if expected.requires_grad:
                assert expected.grad is not None and actual.grad is not None, name
                torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0, msg=name)
            else:
                assert expected.grad is actual.grad is None
        for optimizer in optimizers:
            optimizer.step()
        assert parameter_aliases(candidate) == aliases
        for name, expected in reference.state_dict().items():
            torch.testing.assert_close(candidate.state_dict()[name], expected, rtol=0, atol=0, msg=name)


def test_numerics_entry_has_independent_experts_and_complete_ties():
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaTextExperts

    prepared = prepare(ENTRY, steps=2)
    assert prepared.model.objective is not prepared.reference.objective
    assert prepared.tied_params == parameter_aliases(prepared.model) == parameter_aliases(prepared.reference)
    assert len(prepared.tied_params) > 20
    assert all(
        isinstance(layer.experts, Gemma4GroupedExperts) for layer in prepared.model.backbone.model.decoder.layers
    )
    assert all(
        isinstance(layer.experts, DiffusionGemmaTextExperts)
        for layer in prepared.reference.backbone.model.decoder.layers
    )
    spec = model_zoo[ENTRY][4].numerics
    assert spec.token_loss is None and spec.unused_params == ()
    assert prepared.model.backbone.is_gradient_checkpointing
    assert prepared.reference.backbone.is_gradient_checkpointing
    for batch in prepared.batches:
        assert batch["canvas_mask"].sum(-1).tolist() == [4, 2]
        state = torch.get_rng_state().clone()
        expected = prepared.reference(**batch)
        actual = prepared.model(**batch)
        assert torch.equal(state, torch.get_rng_state())
        for name in ("logits", "encoder_logits", "loss"):
            torch.testing.assert_close(actual[name], expected[name], rtol=1e-6, atol=1e-6)
