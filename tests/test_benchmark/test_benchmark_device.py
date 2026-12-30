"""Self-tests of the benchmark framework on CUDA or NPU devices: allocator statistics, multi-rank runs and the
real-size model_zoo declarations."""

import pytest
import torch
import transformers

import colossalai
from colossalai.accelerator import get_accelerator
from colossalai.testing import rerun_if_address_is_in_use, spawn
from tests.kit.benchmark import BenchmarkSpec
from tests.kit.benchmark.config.model import DEFAULT_IMPLEMENTATION, RANDOM, spec_of
from tests.kit.benchmark.config.setup import Setup
from tests.kit.benchmark.entries import use_colossalai_moe
from tests.kit.benchmark.metrics.compute import DEVICE, counted_flops_per_token, lookup, moe_decoder_flops_per_token
from tests.kit.benchmark.scenarios.compare import run_compare
from tests.kit.benchmark.scenarios.scaling import run_scaling
from tests.kit.benchmark.scenarios.search import probe
from tests.kit.benchmark.scenarios.single import run_single
from tests.test_benchmark.test_benchmark_core import TINY, tiny_llama, tiny_qwen3_moe


def tiny_eager():
    return tiny_llama("eager")


def tiny_qwen3_moe_grouped_mm():
    return tiny_qwen3_moe("grouped_mm")


# eager attention materializes the score matrix, so that long sequences need memory: for checkpointing and OOM tests
EAGER = BenchmarkSpec(models={"tiny": tiny_eager}, seq_len=16, micro_batch=2)
TINY_MOE_CUDA = BenchmarkSpec(
    models={"tiny": tiny_qwen3_moe_grouped_mm},
    seq_len=16,
    micro_batch=2,
    flops_fn=moe_decoder_flops_per_token,
    implementations={"colossalai_moe": use_colossalai_moe},
    count_on_device=True,
)


def _devices() -> int:
    accelerator = get_accelerator()
    return 0 if accelerator.name == "cpu" else accelerator.device_count()


def _setup(config, seq_len=16, **kwargs):
    return Setup(
        entry="tiny",
        size="tiny",
        config=config,
        seq_len=seq_len,
        micro_batch=2,
        warmup_steps=1,
        timed_steps=3,
        weights=RANDOM,
        **kwargs,
    )


@pytest.mark.skipif(_devices() < 1, reason="needs a device")
@pytest.mark.parametrize(
    "config", ["zero2_bf16", "zero1_bf16_offload", "gemini_bf16", "fsdp_bf16", "ddp_fp16", "hybrid_zero2_bf16"]
)
@rerun_if_address_is_in_use()
def test_memory_statistics_are_ordered(config):
    measurement = run_single(_setup(config), repeats=1, spec=TINY)
    summary = measurement["summary"]
    memory = summary["memory_bytes"]
    assert 0 < memory["allocated_peak"] <= memory["reserved_peak"] <= memory["device_peak"] <= memory["device_total"]
    assert memory["setup_allocated"] <= memory["allocated_peak"]
    assert summary["repeats"][0]["loss_finite"]
    assert 0 < summary["time"]["forward_backward_share"] < 1
    device = measurement["runs"][0]["environment"]["device_name"]
    assert device
    if lookup(device, measurement["peak"]["dtype"]) is not None:
        assert 0 < summary["utilization"]["mfu_nominal"] < summary["utilization"]["mfu_measured"] < 1


@pytest.mark.skipif(_devices() < 1, reason="needs a device")
@rerun_if_address_is_in_use()
def test_gradient_checkpointing_lowers_the_activation_peak():
    # a long sequence through eager attention, so that the activations kept for backward dominate the peak
    plain = run_single(_setup("zero2_bf16", seq_len=2048), repeats=1, spec=EAGER)
    checkpointed = run_single(_setup("zero2_bf16", seq_len=2048, gradient_checkpointing=True), repeats=1, spec=EAGER)
    assert checkpointed["setup"]["gradient_checkpointing"]
    peak = "allocated_peak"
    assert checkpointed["summary"]["memory_bytes"][peak] < 0.8 * plain["summary"]["memory_bytes"][peak]


@pytest.mark.skipif(_devices() < 2, reason="needs two devices")
@rerun_if_address_is_in_use()
def test_two_ranks_count_every_rank_tokens():
    summary = run_single(_setup("zero2_bf16", devices=2), repeats=1, spec=TINY)["summary"]
    assert summary["devices"] == 2
    assert summary["time"]["tokens_per_step"] == 2 * 2 * 16
    assert summary["time"]["tokens_per_s"] == pytest.approx(2 * summary["time"]["tokens_per_s_per_device"])


# parameter counts of the published checkpoints, in billions
EXPECTED_PARAMETERS = {
    ("transformers_llama_for_causal_lm", "1b"): 1.24,
    ("transformers_llama_for_causal_lm", "8b"): 8.03,
    ("transformers_qwen3_for_causal_lm", "0.6b"): 0.60,
    ("transformers_qwen3_for_causal_lm", "1.7b"): 1.72,
    ("transformers_qwen3_for_causal_lm", "8b"): 8.19,
}


def _declared():
    # needs the whole model_zoo (timm, torchvision, ...), which only the GPU image installs
    from tests.kit.model_zoo import model_zoo

    return {
        (name, size): (entry[4].benchmark, fn)
        for name, entry in model_zoo.items()
        if entry[4] is not None and entry[4].benchmark is not None
        for size, fn in entry[4].benchmark.models.items()
    }


def test_real_sizes_match_the_published_models():
    declared = {key: fn for key, (_, fn) in _declared().items()}
    assert set(EXPECTED_PARAMETERS) <= set(declared)
    for key, billions in EXPECTED_PARAMETERS.items():
        with torch.device("meta"):
            model = declared[key]()
        assert sum(p.numel() for p in model.parameters()) / 1e9 == pytest.approx(billions, abs=0.01), key


def test_flops_formulas_match_the_counted_flops():
    for (name, size), (spec, fn) in _declared().items():
        if spec.flops_fn is None:
            continue
        with torch.device("meta"):
            formula = spec.flops_fn(fn(), spec.seq_len)
        counted = counted_flops_per_token(spec, size, spec.seq_len, micro_batch=1)
        assert counted == pytest.approx(formula, rel=0.02), (name, size)


@pytest.mark.skipif(_devices() < 1, reason="needs a device")
@rerun_if_address_is_in_use()
def test_a_real_out_of_memory_is_recognized():
    # eager attention over a million tokens: the score matrix alone is terabytes
    assert probe(_setup("zero2_bf16", seq_len=2**20), EAGER) == {"fits": False, "reason": "out of device memory"}
    assert probe(_setup("zero2_bf16"), EAGER)["fits"]


@pytest.mark.skipif(_devices() < 2, reason="needs two devices")
@rerun_if_address_is_in_use()
def test_scaling_reads_communication_from_the_profiler():
    one, two = run_scaling(_setup("zero2_bf16"), counts=(1, 2), repeats=1, spec=TINY)["curve"]
    assert one["devices"] == 1 and two["devices"] == 2
    if get_accelerator().name == "cuda":
        # ZeRO-2 on two devices reduce-scatters gradients and all-gathers parameters every step
        assert 0 < two["exposed_communication"] <= two["communication"] < 1


@pytest.mark.skipif(_devices() < 2, reason="needs two devices")
@rerun_if_address_is_in_use()
def test_fsdp2_baseline_trains_and_compares():
    ours = run_single(_setup("zero2_bf16", devices=2), repeats=1, spec=TINY)
    compared = run_compare(ours, "config", "pytorch_fsdp2_bf16", repeats=1, spec=TINY)
    baseline = compared["measurement"]["summary"]
    assert baseline["repeats"][0]["loss_finite"] and baseline["optimizer"] == "AdamW" and baseline["devices"] == 2
    memory = baseline["memory_bytes"]
    assert 0 < memory["allocated_peak"] <= memory["reserved_peak"]
    assert compared["ratios"]["throughput_ratio"] > 0


def _fsdp2_shards_block_by_block(rank, world_size, port):
    import torch.distributed as dist

    from tests.kit.benchmark.config.plugins import fsdp2_bf16

    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        accelerator = get_accelerator()
        config = transformers.LlamaConfig(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=1024,
            num_hidden_layers=12,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        model = transformers.LlamaForCausalLM(config)
        whole = sum(p.numel() * p.element_size() for p in model.parameters())
        accelerator.reset_peak_memory_stats()
        fsdp2_bf16(model, accelerator.get_current_device())
        # each device holds its half of the shards and, while sharding it, one whole block (1/12 of the model); moving
        # the whole model first, as the baseline used to, needs all of it on every device
        assert accelerator.max_memory_allocated() < 0.75 * whole
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_devices() < 2, reason="needs two devices")
@rerun_if_address_is_in_use()
def test_fsdp2_baseline_never_holds_the_whole_model_on_a_device():
    spawn(_fsdp2_shards_block_by_block, 2)


def test_benchmark_only_entries_and_the_moe_formula():
    from tests.kit.benchmark.entries import ENTRIES

    assert spec_of("qwen3_moe") is ENTRIES["qwen3_moe"] and spec_of("wan2_2_ti2v").searchable == ("micro_batch",)
    expected_experts = "grouped_mm" if hasattr(torch, "_grouped_mm") else None
    assert ENTRIES["qwen3_moe"].models["30b-a3b"].config_overrides.get("experts_implementation") == expected_experts
    assert "colossalai_moe" in ENTRIES["qwen3_moe"].implementations
    # Qwen3-30B-A3B, from its config.json: 30.5 B parameters, 3.3 B of them active per token
    config = transformers.Qwen3MoeConfig(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        num_experts=128,
        num_experts_per_tok=8,
        tie_word_embeddings=False,
    )
    with torch.device("meta"):
        model = transformers.Qwen3MoeForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) / 1e9 == pytest.approx(30.53, abs=0.01)
    # without attention, 6 FLOPs per active weight: the published 3.3 B active parameters less the input embedding
    # (0.31 B, a lookup) and the norms
    active = moe_decoder_flops_per_token(model, 0) / 6
    assert active / 1e9 == pytest.approx(3.3 - 0.31, abs=0.1)


@pytest.mark.skipif(
    _devices() < 2 or get_accelerator().name != "cuda" or not hasattr(torch, "_grouped_mm"),
    reason="needs two CUDA devices with torch._grouped_mm",
)
@rerun_if_address_is_in_use()
def test_qwen3_moe_colossalai_implementation_compares_under_gemini_bf16():
    ours = run_single(
        _setup("gemini_bf16", devices=2, implementation="colossalai_moe"),
        repeats=1,
        spec=TINY_MOE_CUDA,
    )
    compared = run_compare(ours, "implementation", DEFAULT_IMPLEMENTATION, repeats=1, spec=TINY_MOE_CUDA)
    for measurement in (ours, compared["measurement"]):
        summary = measurement["summary"]
        memory = summary["memory_bytes"]
        assert summary["repeats"][0]["loss_finite"]
        assert 0 < memory["allocated_peak"] <= memory["reserved_peak"] <= memory["device_peak"]
        assert measurement["flops"]["counted_on"] == DEVICE
        assert measurement["flops"]["unseen_masks"] == 0
        assert abs(measurement["flops"]["difference"]) < 0.05
    assert compared["ratios"]["throughput_ratio"] > 0

    checkpointed = run_single(
        _setup("gemini_bf16", devices=2, implementation="colossalai_moe", gradient_checkpointing=True),
        repeats=1,
        spec=TINY_MOE_CUDA,
    )
    assert checkpointed["summary"]["repeats"][0]["loss_finite"]
    assert checkpointed["flops"]["counted_on"] == DEVICE
    assert checkpointed["flops"]["unseen_masks"] == 0
    assert checkpointed["flops"]["hardware_flops_per_token"] > checkpointed["flops"]["model_flops_per_token"]


def _count_on_device_sharded_gemini_gc(rank, world_size, port):
    import torch.distributed as dist

    from colossalai.booster import Booster
    from colossalai.booster.plugin import GeminiPlugin
    from colossalai.nn.optimizer import HybridAdam
    from tests.kit.benchmark.config.model import enable_checkpointing
    from tests.kit.benchmark.runner.counting import count_on_device

    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        accelerator = get_accelerator()
        torch.manual_seed(0)
        # Size experts so each gate_up_proj (8 * 128 * 64 = 65,536 elements) fills its own sharded chunk,
        # separate from self_attn, ensuring expert storage is released to size 0 during attention backward.
        config = transformers.Qwen3MoeConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
            attn_implementation="sdpa",
            experts_implementation="grouped_mm",
            use_cache=False,
        )
        model = use_colossalai_moe(transformers.Qwen3MoeForCausalLM(config))
        enable_checkpointing(model, True)
        model.train()
        formula = moe_decoder_flops_per_token(model, 16)
        plugin = GeminiPlugin(precision="bf16", min_chunk_size_m=0.001, search_range_m=0)
        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=1e-3)
        model, optimizer, *_ = booster.boost(model, optimizer)

        sharded_chunks = [
            chunk for group in model.chunk_manager.chunk_groups.values() for chunk in group if not chunk.keep_gathered
        ]
        assert len(sharded_chunks) >= 2
        for layer in model.unwrap().model.layers:
            expert_chunk = model.chunk_manager.get_chunk(layer.mlp.experts.gate_up_proj)
            attn_chunk = model.chunk_manager.get_chunk(layer.self_attn.q_proj.weight)
            assert not expert_chunk.keep_gathered
            assert expert_chunk is not attn_chunk

        device = accelerator.get_current_device()
        generator = torch.Generator().manual_seed(rank)
        input_ids = torch.randint(model.unwrap().config.vocab_size, (2, 16), generator=generator).to(device)

        def step():
            loss = model(input_ids=input_ids, labels=input_ids).loss
            booster.backward(loss, optimizer)
            optimizer.step()
            optimizer.zero_grad()

        step()
        flops, unseen = count_on_device(step, {})
        assert unseen == 0
        assert flops / input_ids.numel() > formula
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    _devices() < 2 or get_accelerator().name != "cuda" or not hasattr(torch, "_grouped_mm"),
    reason="needs two CUDA devices with torch._grouped_mm",
)
@rerun_if_address_is_in_use()
def test_count_on_device_handles_sharded_gemini_with_non_reentrant_checkpointing():
    spawn(_count_on_device_sharded_gemini_gc, 2)
