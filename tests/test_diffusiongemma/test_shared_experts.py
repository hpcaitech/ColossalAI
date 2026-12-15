"""Shared 2A2/2C3 reuse, preserving DiffusionGemma encoder/decoder aliases."""

import copy

import pytest
import torch

from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.modeling.diffusion_gemma import parameter_aliases, replace_diffusion_gemma_experts
from colossalai.shardformer.modeling.gemma4 import Gemma4GroupedExperts
from tests.kit.model_zoo import model_zoo
from tests.kit.model_zoo.transformers.diffusion_gemma import diffusiongemma_data, diffusiongemma_reference
from tests.kit.numerics import assert_aligned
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
    # Native and dispatched CPU experts backpropagate through different token
    # reduction orders. The observed FP64 relative L2 gradient difference is
    # 8.5e-17; require a bound derived from 64 FP64 rounding spacings, with no
    # absolute floor for small gradients. The common L2 judge is unchanged.
    relative_bound = 64 * torch.finfo(torch.float64).eps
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
                assert torch.isfinite(actual.grad).all() and torch.isfinite(expected.grad).all(), name
                error = (actual.grad - expected.grad).norm()
                norm = expected.grad.norm()
                assert error <= relative_bound * norm, (name, error.item(), norm.item())
            else:
                assert expected.grad is actual.grad is None
        for optimizer in optimizers:
            optimizer.step()
        assert parameter_aliases(candidate) == aliases
        for name, expected in reference.state_dict().items():
            actual = candidate.state_dict()[name]
            assert (actual - expected).norm() <= relative_bound * expected.norm(), name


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
    # Keep both tested implementations in FP32. Calibrate their different
    # expert token/reduction orders against the native FP64 baseline, as the
    # public L2 tests do, rather than imposing an uncalibrated absolute floor.
    truth_model = copy.deepcopy(prepared.reference).double()
    for batch in prepared.batches:
        assert batch["canvas_mask"].sum(-1).tolist() == [4, 2]
        state = torch.get_rng_state().clone()
        expected = prepared.reference(**batch)
        actual = prepared.model(**batch)
        truth = truth_model(**batch)
        assert torch.equal(state, torch.get_rng_state())
        selected = lambda output: {name: output[name] for name in ("logits", "encoder_logits", "loss")}
        report = assert_aligned(selected(actual), selected(expected), selected(truth), tol=1e-6)
        print(report.format())


def test_numerics_projection_excludes_padding_and_has_finite_truth_gradients():
    from tests.kit.model_zoo.transformers.diffusion_gemma import diffusiongemma_output
    from tests.kit.numerics.capture.utils import upstream_loss
    from tests.kit.numerics.compare import flatten_tensors

    torch.manual_seed(0)
    model = diffusiongemma_reference().double()
    batch = diffusiongemma_data()
    raw = model(**batch)
    raw["encoder_logits"].retain_grad()
    raw["logits"].retain_grad()
    output = diffusiongemma_output(raw)
    upstream_loss(flatten_tensors(output, "out"), 0).backward()
    assert torch.count_nonzero(raw["encoder_logits"].grad[~batch["valid_mask"]]) == 0
    assert torch.count_nonzero(raw["logits"].grad[~batch["canvas_mask"]]) == 0
    assert torch.count_nonzero(raw["encoder_logits"].grad[batch["valid_mask"]]) > 0
    assert torch.count_nonzero(raw["logits"].grad[batch["canvas_mask"]]) > 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


def test_shared_policy_lazy_materialization_preserves_all_ties():
    from colossalai.lazy import LazyInitContext

    with LazyInitContext(default_device="cpu"):
        model = diffusiongemma_reference()
    aliases = parameter_aliases(model)
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
    LazyInitContext.materialize(model)
    assert parameter_aliases(model) == aliases
    model(**diffusiongemma_data())["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_shared_backbone_hf_readback_preserves_weights_and_aliases(tmp_path):
    from transformers import DiffusionGemmaForBlockDiffusion

    from colossalai.shardformer.modeling.diffusion_gemma import DiffusionGemmaTrainingModel, freeze_non_text
    from tests.kit.model_zoo.transformers.diffusion_gemma import diffusiongemma_candidate
    from tests.test_diffusiongemma.reference import align_cpu_parameter_storage, official_per_example_loss

    model = diffusiongemma_candidate().eval()
    # Compare serialization in the same native HF arithmetic on both sides.
    # Shared/native arithmetic equivalence has its own independent tests.
    native_before_save = diffusiongemma_reference().eval()
    native_before_save.load_state_dict(model.state_dict())
    model.backbone.save_pretrained(tmp_path)
    backbone = DiffusionGemmaForBlockDiffusion.from_pretrained(
        tmp_path, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager"
    )
    freeze_non_text(backbone)
    loaded = DiffusionGemmaTrainingModel(backbone, official_per_example_loss).eval()
    assert parameter_aliases(loaded) == parameter_aliases(model)
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], parameter, rtol=0, atol=0)
    align_cpu_parameter_storage(loaded)
    assert parameter_aliases(loaded) == parameter_aliases(model)
    batch = diffusiongemma_data()
    with torch.no_grad():
        expected, actual = native_before_save(**batch), loaded(**batch)
    for name in ("logits", "encoder_logits"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
