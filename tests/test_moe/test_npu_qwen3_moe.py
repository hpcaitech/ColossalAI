"""Registered HF tiny model on a real NPU, with the shared MoE backend at EP=1.

Gloo supplies process-group metadata only: EP=1 performs no expert collective.
This covers the bare model and policy adapter, not HCCL, DP plugins, or the full
L1 matrix (gradient checkpointing, lazy initialization, and checkpoint I/O).
"""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from colossalai.utils.distributed import destroy_worker_process_group


@pytest.fixture
def npu_ep1_metadata_group(tmp_path):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real Ascend NPU")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires Gloo for the single-rank EP metadata group")
    assert not dist.is_initialized(), "Run this bare-model EP1 test outside an existing distributed group"

    from colossalai.accelerator import get_accelerator, set_accelerator

    previous_accelerator = get_accelerator()
    device = torch.device("npu", torch.npu.current_device())
    set_accelerator("npu")
    try:
        dist.init_process_group(
            "gloo",
            init_method=(tmp_path / "ep1-store").as_uri(),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=60),
        )
        yield device, dist.group.WORLD
    finally:
        try:
            if dist.is_initialized():
                destroy_worker_process_group()
        finally:
            set_accelerator(previous_accelerator)


def test_registered_qwen3_moe_causal_lm_bf16_npu_ep1(npu_ep1_metadata_group):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

    from colossalai.moe import EPMoELayer, NPUExperts
    from colossalai.moe.npu_dispatcher import NPUAllToAllDispatcher
    from colossalai.shardformer import ShardConfig, ShardFormer
    from tests.kit.model_zoo import model_zoo

    device, ep_group = npu_ep1_metadata_group
    factory, data_gen, transform, loss_fn, _ = model_zoo["transformers_qwen3_moe_for_causal_lm"]
    # The registered factory initializes on CPU; preserve the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(705)
        model = factory().to(device=device, dtype=torch.bfloat16).train()
    reference = copy.deepcopy(model)
    sparse = model.model.layers[0].mlp
    original_router = sparse.gate
    original_dense = model.model.layers[1].mlp
    original_parameters = (sparse.experts.gate_up_proj, sparse.experts.down_proj)
    assert isinstance(original_router, Qwen3MoeTopKRouter)
    assert not hasattr(original_dense, "experts")

    model, _ = ShardFormer(
        ShardConfig(
            enable_tensor_parallelism=False,
            ep_group=ep_group,
            extra_kwargs={"moe_backend": "npu"},
        )
    ).optimize(model)
    layer = model.model.layers[0].mlp.experts
    assert isinstance(layer, EPMoELayer)
    assert isinstance(layer.experts, NPUExperts)
    assert isinstance(layer.dispatcher, NPUAllToAllDispatcher)
    assert layer.backend == "npu" and layer.ep_size == 1 and layer.ep_group is ep_group
    assert model.model.layers[0].mlp.gate is original_router
    assert model.model.layers[1].mlp is original_dense
    assert layer.gate_up_proj is original_parameters[0]
    assert layer.down_proj is original_parameters[1]

    # Keep the original model-zoo config and its dense/sparse layers unchanged.
    assert model.config.to_dict() == reference.config.to_dict()
    parameters = dict(model.named_parameters())
    reference_parameters = dict(reference.named_parameters())
    assert parameters.keys() == reference_parameters.keys()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    original_values = [parameter.detach().clone() for parameter in original_parameters]
    data = {name: tensor.to(device) for name, tensor in data_gen().items()}
    actual = model(**data)
    expected = reference(**data)
    loss = loss_fn(transform(actual))
    reference_loss = loss_fn(transform(expected))
    # Existing BF16 native-experts probe tolerances, not the N1-4 cross-device L2 criterion.
    tolerances = {"atol": 5e-3, "rtol": 5e-2}
    assert torch.isfinite(actual.logits).all() and torch.isfinite(loss)
    torch.testing.assert_close(actual.logits, expected.logits, **tolerances)
    torch.testing.assert_close(loss, reference_loss, **tolerances)
    assert actual.router_logits is not None and len(actual.router_logits) == 1

    loss.backward()
    reference_loss.backward()
    for name, parameter in parameters.items():
        other = reference_parameters[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
            torch.testing.assert_close(parameter.grad, other.grad, **tolerances)
    assert original_router.weight.grad is not None
    assert all(parameter.grad is not None for parameter in original_parameters)
    optimizer.step()
    reference_optimizer.step()
    torch.npu.synchronize()
    for name, parameter in parameters.items():
        torch.testing.assert_close(parameter, reference_parameters[name], **tolerances)
    assert any(
        not torch.equal(parameter, original) for parameter, original in zip(original_parameters, original_values)
    ), "SGD must update the routed expert weights"
    assert layer.gate_up_proj is original_parameters[0]
    assert layer.down_proj is original_parameters[1]
    assert all(
        any(candidate is parameter for candidate in optimizer.param_groups[0]["params"])
        for parameter in original_parameters
    )
    assert layer.experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
