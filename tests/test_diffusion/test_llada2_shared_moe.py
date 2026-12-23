"""Offline LLaDA2 native vs ColossalAI routed experts, including the block diffusion objective."""

import copy
import os
from unittest.mock import patch

import pytest
import torch
import transformers
from huggingface_hub.errors import LocalEntryNotFoundError

from colossalai.moe import EPMoELayer
from colossalai.nn.diffusion import prepare_block_diffusion_inputs, sample_masked_tokens
from colossalai.nn.loss.diffusion import masked_token_cross_entropy
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.modeling.llada2_moe import convert_llada2_moe, export_llada2_moe
from tests.kit.numerics import Trace, assert_aligned
from tests.kit.remote_models import build_remote_model, load_remote_classes, tiny_config

pytestmark = pytest.mark.skipif(transformers.__version__ != "5.17.0", reason="Pinned HF5 compatibility")


def model_pair(key):
    """Initialize the original and adapted models with identical pinned tiny weights."""
    try:
        config = tiny_config(key)
    except LocalEntryNotFoundError:
        if os.getenv("COLOSSALAI_REQUIRE_REMOTE_MODELS") == "1":
            raise
        pytest.skip(f"Missing pinned snapshot: {key}")
    if key == "llada22":
        config.expert_capacity = 3  # exercise real block filtering before token top-2
    torch.manual_seed(42)
    ref = build_remote_model(key, adapted=False, config=copy.deepcopy(config))
    candidate = build_remote_model(key, config=config)
    ref.model.layers[1].mlp.gate.expert_bias.copy_(torch.linspace(-0.02, 0.02, config.num_experts))
    candidate.load_state_dict(ref.state_dict(), strict=True)
    candidate, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(candidate)
    return ref, candidate


def native_layout(model, gradients=False, packed_type=EPMoELayer):
    """Expose fused local experts under their original global HF names."""
    layers = {name: m for name, m in model.named_modules() if isinstance(m, packed_type)}
    for name, param in model.named_parameters():
        tensor = param.grad if gradients else param.detach()
        assert tensor is not None, name
        prefix, _, field = name.rpartition(".")
        if prefix not in layers:
            yield name, tensor
            continue
        layer = layers[prefix]
        indices = layer.local_expert_range if isinstance(layer, EPMoELayer) else range(len(layer))
        for local, index in enumerate(indices):
            if field == "gate_up_proj":
                gate, up = tensor[local].chunk(2)
                yield f"{prefix}.{index}.gate_proj.weight", gate
                yield f"{prefix}.{index}.up_proj.weight", up
            else:
                assert field == "down_proj"
                yield f"{prefix}.{index}.down_proj.weight", tensor[local]


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_numerics_entry(key):
    """The packed reference must preserve the untouched HF model's logits and every gradient."""
    from tests.kit.model_zoo import model_zoo
    from tests.kit.model_zoo.transformers.llada2 import _OfficialExperts

    official, _ = model_pair(key)
    factory, data, transform, criterion, attribute = model_zoo[f"transformers_{key}_moe"]
    spec = attribute.numerics
    candidate = factory()
    assert isinstance(candidate.model.layers[1].mlp.experts, EPMoELayer)
    reference = spec.reference_fn()
    reference.load_state_dict(candidate.state_dict(), strict=True)
    state = dict(native_layout(candidate))
    buffers = dict(candidate.named_buffers())
    state.update({k: v for k, v in candidate.state_dict().items() if k in buffers})
    official.load_state_dict(state, strict=True)
    batch = data()
    assert batch["labels"][:, 8:].eq(-100).all()
    expected = official(**batch)
    actual = reference(**batch)
    torch.testing.assert_close(transform(actual), transform(expected), rtol=0, atol=0)
    loss = criterion(transform(actual))
    torch.testing.assert_close(spec.token_loss.loss(actual, batch) / spec.token_loss.count(batch), loss)
    expected.loss.backward()
    loss.backward()
    gradients = dict(native_layout(reference, gradients=True, packed_type=_OfficialExperts))
    torch.testing.assert_close(gradients, dict(native_layout(official, gradients=True)), rtol=0, atol=0)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_replicated_hf_reload(key, tmp_path):
    """HF must restore the replicated layout and values without affecting native configs."""
    _, model = model_pair(key)
    config = model.config
    convert_llada2_moe(model, local_only=True, grouped_mm=False)
    assert not hasattr(config, "colossalai_local_experts")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    inputs, labels = batch_for(177)
    masked_token_cross_entropy(model(**inputs).logits[:, : labels.size(1)], labels).backward()
    optimizer.step()
    model.save_pretrained(tmp_path)
    # HF chooses an attention backend again on reload. Match the eager tiny fixture.
    loaded = type(model).from_pretrained(tmp_path, local_files_only=True, attn_implementation="eager").train()
    assert isinstance(loaded.model.layers[1].mlp.experts, EPMoELayer)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs).logits, model(**inputs).logits, rtol=0, atol=0)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_hf_export(key, tmp_path):
    """Unpack a trained checkpoint, including the router buffer, and reject single-rank slices."""
    _, model = model_pair(key)
    convert_llada2_moe(model, local_only=True)
    inputs, labels = batch_for(177)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    masked_token_cross_entropy(model(**inputs).logits[:, : labels.size(1)], labels).backward()
    optimizer.step()
    partial = model.state_dict()
    name = "model.layers.1.mlp.experts.gate_up_proj"
    partial[name] = partial[name][:2]
    with pytest.raises(ValueError, match="Gather all shards"):
        export_llada2_moe(model, tmp_path, state_dict=partial)
    export_llada2_moe(model, tmp_path, max_shard_size="100KB")
    _, _, original_class = load_remote_classes(key)
    native = original_class.from_pretrained(tmp_path, local_files_only=True, attn_implementation="eager").train()
    assert isinstance(native.model.layers[1].mlp.experts, torch.nn.ModuleList)
    assert not hasattr(native.config, "colossalai_local_experts")
    assert model.config.colossalai_local_experts == "grouped_mm"
    torch.testing.assert_close(dict(native.named_parameters()), dict(native_layout(model)), rtol=0, atol=0)
    torch.testing.assert_close(native.model.layers[1].mlp.gate.expert_bias, model.model.layers[1].mlp.gate.expert_bias)
    with torch.no_grad():
        torch.testing.assert_close(native(**inputs).logits, model(**inputs).logits, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_grouped_autocast(key):
    """An FP32 residual stream still needs three BF16 GEMMs under AMP."""
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("requires torch._grouped_mm")
    _, model = model_pair(key)
    convert_llada2_moe(model, local_only=True)
    inputs, _ = batch_for(177)
    with patch.object(torch, "_grouped_mm", wraps=torch._grouped_mm) as mm, torch.autocast("cpu", dtype=torch.bfloat16):
        model(**inputs)
    assert mm.call_count == 3
    for call in mm.call_args_list:
        assert call.args[0].dtype == call.args[1].dtype == torch.bfloat16


def batch_for(seed):
    """Generate the same noisy and clean sequences for both models."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 128, (2, 8), generator=g)
    target = torch.ones_like(ids, dtype=torch.bool)
    target[:, :2] = False
    batch = sample_masked_tokens(ids, 2, target_mask=target, generator=g, timesteps=torch.tensor([0.5, 0.8]))
    return prepare_block_diffusion_inputs(batch, 4), batch.labels


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_shared_moe_training(key):
    """Check routing, the diffusion objective, gradients, updates and a strict reload."""
    ref, model = model_pair(key)
    dense = model.model.layers[0].mlp
    sparse = model.model.layers[1].mlp
    convert_llada2_moe(model, grouped_mm=False)
    converted = model.model.layers[1].mlp
    assert model.model.layers[0].mlp is dense
    assert converted.gate is sparse.gate and converted.shared_experts is sparse.shared_experts
    assert isinstance(converted.experts, EPMoELayer)
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0) for m in (ref, model)]
    for seed in (177, 195):
        for opt in opts:
            opt.zero_grad()
        inputs, labels = batch_for(seed)
        expected = ref(
            **inputs,
            labels=torch.cat([labels, torch.full_like(labels, -100)], 1),
            output_router_logits=True,
            use_cache=False,
        )
        actual = model(**inputs, output_router_logits=True, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(actual.router_logits, expected.router_logits)
        loss = masked_token_cross_entropy(actual.logits[:, : labels.size(1)], labels)
        torch.testing.assert_close(loss, expected.loss)
        expected.loss.backward()
        loss.backward()
        torch.testing.assert_close(
            dict(native_layout(model, True)), dict(native_layout(ref, True)), atol=3e-6, rtol=3e-5
        )
        for opt in opts:
            opt.step()
        torch.testing.assert_close(dict(native_layout(model)), dict(native_layout(ref)), atol=3e-6, rtol=3e-5)
    _, restored = model_pair(key)
    convert_llada2_moe(restored, grouped_mm=False)
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        expected = ref.eval()(**inputs, use_cache=False).logits
        actual = restored.eval()(**inputs, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_shared_moe_resume(key, tmp_path):
    """A fresh converted model and AdamW must reproduce the uninterrupted next step."""

    def build():
        _, model = model_pair(key)
        convert_llada2_moe(model, grouped_mm=False)
        return model, torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step(model, optimizer, seed):
        optimizer.zero_grad(set_to_none=True)
        inputs, labels = batch_for(seed)
        output = model(**inputs, output_router_logits=True, use_cache=False)
        loss = masked_token_cross_entropy(output.logits[:, : labels.size(1)], labels)
        loss.backward()
        optimizer.step()
        return loss.detach(), output.logits.detach(), output.router_logits[0][1]

    model, optimizer = build()
    step(model, optimizer, 177)
    path = tmp_path / "training.pt"
    torch.save((model.state_dict(), optimizer.state_dict()), path)
    expected = step(model, optimizer, 195)

    restored, restored_optimizer = build()
    weights, state = torch.load(path, map_location="cpu", weights_only=True)
    restored.load_state_dict(weights, strict=True)
    restored_optimizer.load_state_dict(state)
    actual = step(restored, restored_optimizer, 195)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(restored_optimizer.state_dict(), optimizer.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_shared_moe_rejects_partial_freeze(key):
    """A packed parameter cannot retain independent per-expert requires_grad flags."""
    _, model = model_pair(key)
    layer = model.model.layers[1]
    original = layer.mlp
    original.experts[0].requires_grad_(False)
    with pytest.raises(ValueError, match="partially frozen"):
        convert_llada2_moe(model, grouped_mm=False)
    assert layer.mlp is original


@pytest.mark.parametrize("key", ["llada21", "llada22"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_block_numerics(key, dtype):
    """Compare grouped GEMMs to native experts with the project's baseline-error rule."""
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("requires torch._grouped_mm")
    ref, candidate = model_pair(key)
    g = torch.Generator().manual_seed(491)
    x = torch.randn(2, 8, 64, generator=g, dtype=torch.float64)
    upstream = torch.randn(x.shape, generator=g, dtype=torch.float64)

    def capture(block, precision):
        inputs = x.to(precision).detach().requires_grad_()
        output, (_, indices) = block.to(precision)(inputs)
        (output * upstream.to(precision)).sum().backward()
        return Trace({"out": output, "grad/input": inputs.grad, **dict(native_layout(block, True))}), indices

    block = ref.model.layers[1].mlp
    # The native gate explicitly casts its input and weight to FP32 even for the FP64 oracle.
    truth, _ = capture(copy.deepcopy(block), torch.float64)
    baseline, routes = capture(block, dtype)
    convert_llada2_moe(candidate)
    converted = candidate.model.layers[1].mlp
    assert converted.experts.dispatcher.reduce_grad_by_slot
    with patch.object(torch, "_grouped_mm", wraps=torch._grouped_mm) as grouped_mm:
        actual, actual_routes = capture(converted, dtype)
    assert grouped_mm.call_count == 3  # gate, up and down are independently grouped
    assert torch.equal(routes, actual_routes)
    assert_aligned(actual, baseline, truth)
