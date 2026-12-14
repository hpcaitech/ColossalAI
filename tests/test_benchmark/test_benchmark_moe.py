"""MoE benchmark selection contracts and an offline tiny model.

Plugin construction is replaced at its boundary in the CPU tests. These checks
prove the requested configuration, not native NPU kernels or distributed ZeRO.
"""

from types import SimpleNamespace

import pytest
import torch
import transformers

from tests.kit.benchmark.config import plugins
from tests.kit.benchmark.config.model import count_input_ids
from tests.kit.benchmark.config.setup import Setup
from tests.kit.benchmark.entries import ENTRIES

MOE_CONFIGS = (
    ("moe_zero1_bf16", 1, 1, False, True),
    ("moe_zero2_bf16", 2, 1, False, True),
    ("moe_zero1_bf16_offload", 1, 1, True, True),
    ("moe_zero2_bf16_offload", 2, 1, True, True),
    ("moe_tp2_zero1_bf16_offload", 1, 2, True, True),
    ("moe_tp2_zero2_bf16_offload", 2, 2, True, True),
    ("moe_tp2_zero1_bf16_offload_temporary_writeback", 1, 2, True, False),
    ("moe_tp2_zero2_bf16_offload_temporary_writeback", 2, 2, True, False),
)


def _plugin_boundary(monkeypatch, accelerator):
    calls = []

    def construct(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(shard_config=SimpleNamespace(extra_kwargs={}))

    monkeypatch.setattr(plugins, "MoeHybridParallelPlugin", construct, raising=False)
    monkeypatch.setattr(plugins, "get_accelerator", lambda: SimpleNamespace(name=accelerator), raising=False)
    return calls


@pytest.mark.parametrize("name,stage,tp,offload,writeback_cache", MOE_CONFIGS)
@pytest.mark.parametrize("accelerator,backend", [("npu", "npu"), ("cuda", "torch")])
def test_moe_configs_select_the_shared_backend_and_real_stage(
    monkeypatch, name, stage, tp, offload, writeback_cache, accelerator, backend
):
    calls = _plugin_boundary(monkeypatch, accelerator)
    config = plugins.CONFIGS[name]
    policy = object()
    plugin = config.plugin_fn(custom_policy=policy)

    assert config.dtype == "bf16" and config.takes_policy
    assert config.moe and config.tp_size == tp
    assert config.cpu_optimizer is offload
    assert len(calls) == 1
    requested = calls[0]
    assert requested["zero_stage"] == stage
    assert requested["tp_size"] == tp
    assert requested["ep_size"] == requested["pp_size"] == 1
    assert requested["precision"] == "bf16"
    assert requested["cpu_offload"] is offload
    assert requested["offload_writeback_cache"] is writeback_cache
    assert requested["overlap_communication"] is False
    assert requested["overlap_allgather"] is False
    assert requested["custom_policy"] is policy
    assert plugin.shard_config.extra_kwargs["moe_backend"] == backend
    assert plugin.shard_config.extra_kwargs["moe_combine_mode"] == "hf_eager"


def test_moe_factory_rejects_cpu_before_constructing_a_device_plugin(monkeypatch):
    calls = _plugin_boundary(monkeypatch, "cpu")
    with pytest.raises(ValueError, match="CPU|cpu"):
        plugins._moe_plugin(2)
    assert not calls


@pytest.mark.parametrize("config", ["moe_zero2_bf16", "moe_tp2_zero2_bf16_offload"])
def test_moe_plugin_rejects_duplicate_expert_replacement(config):
    with pytest.raises(ValueError, match="applying colossalai_moe a second time"):
        Setup(
            entry="qwen3_moe",
            size="30b-a3b",
            config=config,
            seq_len=16,
            micro_batch=1,
            devices=2,
            implementation="colossalai_moe",
        )


def test_generic_dp_keeps_upstream_colossalai_moe_implementation():
    setup = Setup(
        entry="qwen3_moe",
        size="30b-a3b",
        config="ddp_fp32",
        seq_len=16,
        micro_batch=1,
        devices=2,
        implementation="colossalai_moe",
    )
    assert setup.implementation == "colossalai_moe"


@pytest.mark.parametrize("devices", [1, 3, 5])
def test_tp2_setup_rejects_an_incomplete_tp_group(devices):
    with pytest.raises(ValueError, match="divisible|multiple|TP"):
        Setup(
            entry="qwen3_moe_tiny",
            size="tiny",
            config="moe_tp2_zero2_bf16_offload",
            seq_len=16,
            micro_batch=1,
            devices=devices,
        )


@pytest.mark.parametrize("devices", [2, 4, 8])
def test_tp2_setup_accepts_complete_groups(devices):
    setup = Setup(
        entry="qwen3_moe_tiny",
        size="tiny",
        config="moe_tp2_zero2_bf16_offload",
        seq_len=16,
        micro_batch=1,
        devices=devices,
    )
    assert setup.devices == devices


def test_existing_plugin_names_keep_their_original_implementations():
    assert plugins.CONFIGS["zero2_bf16"].plugin_fn.func is plugins.LowLevelZeroPlugin
    assert plugins.CONFIGS["hybrid_zero2_bf16"].plugin_fn.func is plugins.HybridParallelPlugin
    for name in ("ddp_fp32", "zero1_bf16", "zero2_bf16_offload", "gemini_bf16", "hybrid_zero2_bf16"):
        assert not plugins.CONFIGS[name].moe
        assert plugins.CONFIGS[name].tp_size == 1


def test_tiny_moe_builds_and_updates_without_hub_access(monkeypatch):
    import huggingface_hub

    def no_download(*args, **kwargs):
        pytest.fail("the tiny benchmark must not access the Hub")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", no_download)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", no_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_download)
    spec = ENTRIES["qwen3_moe_tiny"]
    model = spec.build("tiny", pretrained=False)
    assert isinstance(model, transformers.Qwen3MoeForCausalLM)
    assert model.config.num_key_value_heads % 2 == 0
    assert model.config.moe_intermediate_size % 2 == 0
    assert model.config.num_experts_per_tok <= 8

    generator = torch.Generator().manual_seed(17)
    batch = spec.batch_fn(model, 2, 16, generator)
    assert batch["input_ids"].shape == batch["labels"].shape == (2, 16)
    assert torch.equal(batch["input_ids"], batch["labels"])
    assert count_input_ids(batch) == spec.tokens_fn(batch) == 32

    parameter = model.model.layers[0].mlp.experts.down_proj
    before = parameter.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = spec.loss_fn(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(parameter, before)
