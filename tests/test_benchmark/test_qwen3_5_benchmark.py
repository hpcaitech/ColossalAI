"""Offline tests for the 9B benchmark and the matching text-only numerical entries."""

from unittest.mock import patch

import pytest
import torch
import transformers

from tests.kit.benchmark.config.model import spec_of
from tests.kit.benchmark.metrics.compute import count_flops
from tests.kit.model_zoo import model_zoo
from tests.kit.model_zoo.transformers.qwen3_5_fused import FUSED_ENTRIES_ENABLED
from tests.kit.numerics.capture.utils import tie_problems

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen3_5ForCausalLM"), reason="Qwen3.5 requires transformers v5"
)
ENTRY = "transformers_qwen3_5_9b_text"


def test_9b_benchmark_real_shape_and_fused_layout():
    from colossalai.shardformer.layer import FusedGatedDeltaNet

    spec = spec_of(ENTRY)
    assert spec.implementation_names == ("default", "fused")
    with torch.device("meta"):
        reference = spec.build("9b")
        # This checks the module layout only. The kernel tests use a CUDA device.
        with patch("colossalai.shardformer.layer.gated_delta_net._load_fla_kernel"):
            fused = spec.build("9b", "fused")
    assert not any(isinstance(m, FusedGatedDeltaNet) for m in reference.modules())
    assert sum(isinstance(m, FusedGatedDeltaNet) for m in fused.modules()) == 24
    assert reference.state_dict().keys() == fused.state_dict().keys()
    for model in (reference, fused):
        assert not model.config.text_config.use_cache
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 8_953_803_264
        assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == 456_010_480


def test_9b_non_aligned_sequence_flops():
    spec = spec_of(ENTRY)
    with torch.device("meta"):
        formula = spec.flops_fn(spec.build("9b"), 257)
    counted = count_flops(spec, "9b", seq_len=257, micro_batch=1)
    assert counted["unseen_masks"] == 0
    assert counted["per_token"] == pytest.approx(formula, rel=0.02)


def test_9b_seeded_text_batch_and_tiny_reference_backward():
    spec = spec_of(ENTRY)
    model = model_zoo[ENTRY][0]()
    spec.prepare_fn(model)

    def sample(seed):
        return spec.batch_fn(model, 2, 65, torch.Generator().manual_seed(seed))

    batch = sample(0)
    ids = batch["input_ids"]
    assert torch.equal(ids, sample(0)["input_ids"])
    assert not torch.equal(ids, sample(1)["input_ids"])
    assert ids.max() < model.config.vision_start_token_id
    assert torch.equal(ids, batch["labels"])
    loss = spec.loss_fn(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.model.visual.parameters())
    assert all(p.grad is not None for p in model.model.language_model.parameters())


@pytest.mark.parametrize(
    "name,ratio,tied",
    [
        ("0_8b_tiny_conditional", 1, True),
        ("2b_tiny", 1, True),
        ("27b_tiny_conditional", 3, False),
    ],
)
def test_tiny_reference_and_acceptance_recipe(name, ratio, tied):
    entry = f"transformers_qwen3_5_{name}"
    native = model_zoo[entry]
    spec = native[4].numerics
    model = native[0]()
    text = model.config.get_text_config()
    assert text.linear_num_value_heads == text.linear_num_key_heads * ratio
    assert bool(spec.tied_params) == tied
    assert tie_problems(model, spec.tied_params) == {}
    assert spec.fp16_loss_scale == 1024.0
    if FUSED_ENTRIES_ENABLED:
        fused_spec = model_zoo[entry + "_fused"][4].numerics
        assert fused_spec.fp16_loss_scale == spec.fp16_loss_scale
        assert fused_spec.blank_control_fn is fused_spec.reference_fn
        assert fused_spec.reference_fn().state_dict().keys() == model.state_dict().keys()
