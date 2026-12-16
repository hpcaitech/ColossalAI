import copy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import colossalai
from colossalai.accelerator import set_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin
from colossalai.moe import EPMoELayer, NPUAllToAllDispatcher, NPUExperts, _npu_combine
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.modeling.qwen3_5_moe import Qwen3_5MoeFusedExperts
from colossalai.tensor.moe_tensor.api import is_moe_tensor
from colossalai.testing import spawn
from colossalai.utils.distributed import destroy_worker_process_group
from tests.kit.model_zoo.transformers.qwen3_5 import freeze_vision_tower
from tests.kit.model_zoo.transformers.qwen3_5_moe import (
    qwen3_5_moe_data,
    tiny_qwen3_5_moe,
    tiny_qwen3_5_moe_for_conditional_generation,
)
from tests.kit.numerics import assert_aligned

NPU_OPTIONS = {"fused_experts": True, "moe_backend": "npu"}


def _optimize(model, **extra_kwargs):
    return ShardFormer(ShardConfig(enable_tensor_parallelism=False, extra_kwargs=extra_kwargs)).optimize(model)[0]


@pytest.mark.parametrize("fused", [False, True])
def test_qwen35_moe_npu_policy_preserves_existing_expert_modes(fused):
    model = tiny_qwen3_5_moe()
    native = model.model.layers[0].mlp.experts
    model = _optimize(model, fused_experts=fused)
    experts = model.model.layers[0].mlp.experts
    if fused:
        assert isinstance(experts, EPMoELayer)
        assert (experts.backend, experts.combine_mode) == ("torch", "fp32")
        assert experts.gate_up_proj is native.gate_up_proj
    else:
        assert experts is native


@pytest.mark.parametrize(
    "options, message",
    [
        ({"moe_backend": "npu"}, "requires fused_experts=True"),
        ({"moe_backend": "cuda", "fused_experts": True}, "Unsupported MoE backend"),
    ],
)
def test_qwen35_moe_npu_policy_rejects_invalid_backend_options(options, message):
    with pytest.raises(ValueError, match=message):
        _optimize(tiny_qwen3_5_moe(), **options)


@pytest.mark.parametrize("top_k", [0, 9, 10])
def test_qwen35_moe_npu_policy_rejects_unsupported_top_k(top_k):
    model = tiny_qwen3_5_moe_for_conditional_generation(experts=16, top_k=top_k)
    with pytest.raises(ValueError, match="supports top-k"):
        _optimize(model, **NPU_OPTIONS)


def _require_npu(count=1):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.device_count() < count:
        pytest.skip(f"requires {count} NPU device(s)")
    return torch_npu


def _expert_trace(experts, device, dtype, tokens, indices, weights, upstream):
    experts = experts.to(device=device, dtype=dtype)
    tokens = tokens.to(device=device, dtype=dtype).detach().requires_grad_(True)
    weights = weights.to(device=device, dtype=dtype).detach().requires_grad_(True)
    output = experts(tokens, indices.to(device), weights)
    gradients = torch.autograd.grad(
        output, (tokens, weights, experts.gate_up_proj, experts.down_proj), upstream.to(device=device, dtype=dtype)
    )
    return {
        name: value.detach().cpu()
        for name, value in zip(("output", "tokens", "routing", "gate_up_proj", "down_proj"), (output, *gradients))
    }


@pytest.mark.parametrize("top_k", [2, 8])
def test_qwen35_moe_npu_routed_experts_align_with_hf_eager(top_k):
    torch_npu = _require_npu()
    device = torch.device("npu", torch.npu.current_device())
    model = tiny_qwen3_5_moe(experts=16, top_k=top_k)
    native = model.model.layers[0].mlp.experts
    generator = torch.Generator().manual_seed(49)
    with torch.no_grad():
        native.gate_up_proj.normal_(std=native.hidden_dim**-0.5, generator=generator)
        native.down_proj.normal_(std=native.intermediate_dim**-0.5, generator=generator)
    shape = (32, native.hidden_dim)
    tokens = torch.randn(shape, generator=generator)
    weights = torch.randn(32, top_k, generator=generator).softmax(dim=-1)
    # Rotate distinct expert IDs across tokens, with expert 15 always cold.
    indices = (torch.arange(32)[:, None] + torch.arange(top_k - 1, -1, -1)) % 15
    upstream = torch.randn(shape, generator=generator)
    npu_experts = Qwen3_5MoeFusedExperts.from_native_module(copy.deepcopy(native), backend="npu")

    truth = _expert_trace(copy.deepcopy(native), "cpu", torch.float64, tokens, indices, weights, upstream)
    ref = _expert_trace(native, device, torch.bfloat16, tokens, indices, weights, upstream)
    with (
        patch.object(torch_npu, "npu_moe_token_permute", wraps=torch_npu.npu_moe_token_permute) as permute,
        patch.object(torch_npu, "npu_moe_token_unpermute", wraps=torch_npu.npu_moe_token_unpermute) as unpermute,
        patch.object(_npu_combine, "_forward", wraps=_npu_combine._forward) as combine,
    ):
        actual = _expert_trace(npu_experts, device, torch.bfloat16, tokens, indices, weights, upstream)
    assert (permute.call_count, unpermute.call_count, combine.call_count) == (1, 1, 1)
    assert npu_experts.experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
    for projection in ("gate_up_proj", "down_proj"):
        assert actual[projection][:-1].flatten(1).count_nonzero(dim=1).gt(0).all()
        assert actual[projection][-1].count_nonzero() == 0
    report = assert_aligned(actual, ref, truth)
    print(f"top_k={top_k}, NPU calls={npu_experts.experts.kernel_calls}\n{report.format()}")


def test_qwen35_moe_npu_causal_lm_preserves_router_and_parameters():
    _require_npu()
    device = torch.device("npu", torch.npu.current_device())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(65)
        model = tiny_qwen3_5_moe()
        data = qwen3_5_moe_data()
    keys = set(model.state_dict())
    block = model.model.layers[0]
    router, shared, attention = block.mlp.gate, block.mlp.shared_expert, block.linear_attn
    gate_up, down = block.mlp.experts.gate_up_proj, block.mlp.experts.down_proj

    model = _optimize(model, **NPU_OPTIONS)
    assert keys == set(model.state_dict())
    assert block.mlp.gate is router and block.mlp.shared_expert is shared and block.linear_attn is attention
    experts = block.mlp.experts
    assert experts.gate_up_proj is gate_up and experts.down_proj is down
    assert not is_moe_tensor(gate_up) and not is_moe_tensor(down)
    assert isinstance(experts.dispatcher, NPUAllToAllDispatcher)
    assert isinstance(experts.experts, NPUExperts)
    assert (experts.backend, experts.combine_mode, experts.ep_size) == ("npu", "hf_eager", 1)

    model = model.to(device=device, dtype=torch.bfloat16).train()
    output = model(**{name: tensor.to(device) for name, tensor in data.items()})
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.aux_loss) and output.aux_loss > 0
    assert len(output.router_logits) == model.config.num_hidden_layers
    output.loss.backward()
    for param in (router.weight, experts.gate_up_proj, experts.down_proj):
        assert torch.isfinite(param.grad).all() and param.grad.count_nonzero() > 0
    assert experts.experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}


def _zero2_worker(rank, world_size, port):
    set_accelerator("npu")
    torch.npu.set_device(rank)
    try:
        colossalai.launch(rank, world_size, host="127.0.0.1", port=port, local_rank=rank, seed=45)
        model = _optimize(tiny_qwen3_5_moe_for_conditional_generation(), **NPU_OPTIONS)
        freeze_vision_tower(model)
        layers = [layer for layer in model.modules() if isinstance(layer, EPMoELayer)]
        assert len(layers) == model.config.text_config.num_hidden_layers
        for layer in layers:
            assert layer.ep_size == dist.get_world_size(layer.ep_group) == 1
            assert layer.num_local_experts == model.config.text_config.num_experts
        booster = Booster(plugin=LowLevelZeroPlugin(stage=2, precision="bf16", overlap_communication=False))
        optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=1e-2)
        model, optimizer, _, _, _ = booster.boost(model=model.train(), optimizer=optimizer)
        params = [param for layer in layers for param in (layer.gate_up_proj, layer.down_proj)]
        before = [param.detach().clone() for param in params]
        torch.random.default_generator.manual_seed(1024 + rank)
        device = torch.device("npu", rank)
        batch = {name: tensor.to(device) for name, tensor in qwen3_5_moe_data().items()}
        peer_batch = batch["input_ids"].clone()
        dist.broadcast(peer_batch, src=0)
        if rank != 0:
            assert not torch.equal(batch["input_ids"], peer_batch)

        for _ in range(3):
            optimizer.zero_grad()
            loss = model(**batch).loss
            assert torch.isfinite(loss)
            booster.backward(loss, optimizer)
            optimizer.step()
        for param, original in zip(params, before):
            assert not torch.equal(param, original)
            peer = param.detach().clone()
            dist.broadcast(peer, src=0)
            torch.testing.assert_close(param, peer, atol=0, rtol=0)
        for layer in layers:
            assert layer.experts.kernel_calls == {"forward": 6, "backward_input": 6, "backward_weight": 6}
    finally:
        if dist.is_initialized():
            destroy_worker_process_group()


def test_qwen35_moe_npu_zero2_keeps_expert_updates_in_sync():
    _require_npu(2)
    spawn(_zero2_worker, 2)
