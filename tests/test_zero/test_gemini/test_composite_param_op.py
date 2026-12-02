"""Tests for Gemini composite operator wrappers."""

import json

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.checkpoint_io.utils import save_config_file
from colossalai.moe import EPMoELayer, GroupedMMExperts, ReferenceExperts
from colossalai.nn.optimizer import HybridAdam
from colossalai.tensor.colo_parameter import ColoParameter
from colossalai.tensor.composite_param_op import gemini_param_op, run_module_as_param_op
from colossalai.tensor.param_op_hook import ColoParamOpHook, ColoParamOpHookManager
from colossalai.testing import spawn
from colossalai.zero.gemini.chunk import Chunk
from colossalai.zero.gemini.param_op import (
    GEMINI_EXPERTS_IMPL_NAME,
    enable_gemini_experts_implementation,
    restore_gemini_experts_implementation,
)


class _RecordingHook(ColoParamOpHook):
    def __init__(self):
        self.events = []

    def pre_forward(self, params):
        self.events.append(("pre_fwd", len(params)))

    def post_forward(self, params):
        self.events.append(("post_fwd", len(params)))

    def pre_backward(self, params):
        self.events.append(("pre_bwd", len(params)))

    def post_backward(self, params):
        self.events.append(("post_bwd", len(params)))


def test_gemini_param_op_rejects_dunder():
    with pytest.raises(ValueError):

        @gemini_param_op
        def __call__(x, w):
            return x + w


def test_gemini_param_op_cpu_interception_and_no_recursion():
    @gemini_param_op
    def slice_linear(x, w):
        return F.linear(x, w[0]) + F.linear(x, w[1])

    hook = _RecordingHook()
    x = torch.randn(4, 8, requires_grad=True)
    w = ColoParameter(torch.randn(2, 6, 8), requires_grad=True)

    with ColoParamOpHookManager.use_hooks(hook):
        y = slice_linear(x, w)
        y.sum().backward()

    # Entire composite op must fire pre/post forward and pre/post backward exactly once,
    # NOT twice for w[0] and w[1].
    assert hook.events == [("pre_fwd", 1), ("post_fwd", 1), ("pre_bwd", 1), ("post_bwd", 1)]


def test_run_module_as_param_op_cpu_interception():
    class _MiniViewMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = ColoParameter(torch.randn(2, 6, 8), requires_grad=True)
            self.tied_w = self.w

        def _impl(self, x):
            assert self.w is self.tied_w
            return F.linear(x, self.w[0]) + F.linear(x, self.tied_w[1])

        def forward(self, x):
            return run_module_as_param_op(self, self._impl, x)

    hook = _RecordingHook()
    mod = _MiniViewMod()
    original_weight = mod.w
    x = torch.randn(4, 8, requires_grad=True)
    calls = []

    with torch.no_grad():
        expected = mod(x + 1)

    def pre_hook(module, args):
        calls.append("pre")
        return (args[0] + 1,)

    def post_hook(module, args, output):
        calls.append("post")

    mod.register_forward_pre_hook(pre_hook)
    mod.register_forward_hook(post_hook)

    with ColoParamOpHookManager.use_hooks(hook):
        y = mod(x)
        y.sum().backward()

    assert calls == ["pre", "post"]
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    assert mod.w is mod.tied_w is original_weight
    assert hook.events == [("pre_fwd", 1), ("post_fwd", 1), ("pre_bwd", 1), ("post_bwd", 1)]


def test_run_module_as_param_op_restores_parameters_on_error():
    class _FailingModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = ColoParameter(torch.ones(1))

        def _raise_in_forward(self):
            assert self.w is not original_weight
            raise RuntimeError("composite forward failed")

        def forward(self):
            return run_module_as_param_op(self, self._raise_in_forward)

    mod = _FailingModule()
    original_weight = mod.w

    with ColoParamOpHookManager.use_hooks(_RecordingHook()):
        with pytest.raises(RuntimeError, match="composite forward failed"):
            mod()

    assert mod.w is original_weight
    assert not mod._gemini_inside


@gemini_param_op
def _slice_experts_op(x: torch.Tensor, gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for idx in range(gate_up_proj.size(0)):
        gate, up = F.linear(x, gate_up_proj[idx]).chunk(2, dim=-1)
        out = out + F.linear(F.silu(gate) * up, down_proj[idx])
    return out


@gemini_param_op
def _grouped_mm_op(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(x, weight.transpose(1, 2), offs=offs)


@gemini_param_op
def _squeeze_view_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight.squeeze(1).transpose(0, 1))


def test_enable_restore_hf_experts_skips_plain_module():
    dense = nn.Linear(8, 8)
    assert enable_gemini_experts_implementation(dense) is False
    restore_gemini_experts_implementation(dense)


def test_hf_experts_implementation_round_trip_and_config_save(tmp_path):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        experts_implementation="eager",
    )
    model = Qwen3MoeForCausalLM(config)
    assert model.config._experts_implementation == "eager"

    try:
        assert enable_gemini_experts_implementation(model) is True
        assert model.config._experts_implementation == GEMINI_EXPERTS_IMPL_NAME
        assert enable_gemini_experts_implementation(model) is True
        assert model.config._experts_implementation == GEMINI_EXPERTS_IMPL_NAME

        save_config_file(model, str(tmp_path))
        saved_config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert "_gemini_orig_experts_impl" not in saved_config
    finally:
        restore_gemini_experts_implementation(model)

    assert model.config._experts_implementation == "eager"


class _ModuleOpExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 32, 32) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(4, 32, 16) * 0.02)

    def _impl(self, h: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for idx in range(self.gate_up_proj.size(0)):
            gate, up = F.linear(h, self.gate_up_proj[idx]).chunk(2, dim=-1)
            out = out + F.linear(F.silu(gate) * up, self.down_proj[idx])
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return run_module_as_param_op(self, self._impl, h)


class _CompositeViewModel(nn.Module):
    def __init__(self, mode: str, use_checkpoint: bool = False, use_reentrant: bool = False):
        super().__init__()
        self.mode = mode
        self.use_checkpoint = use_checkpoint
        self.use_reentrant = use_reentrant
        self.in_proj = nn.Linear(32, 32, bias=False)
        if mode in ("slice", "grouped_mm"):
            self.gate_up_proj = nn.Parameter(torch.randn(4, 32, 32) * 0.02)
            self.down_proj = nn.Parameter(torch.randn(4, 32, 16) * 0.02)
            self.out_proj = nn.Linear(32, 32, bias=False)
        elif mode == "module_op":
            self.block = _ModuleOpExperts()
            self.out_proj = nn.Linear(32, 32, bias=False)
        elif mode == "reshape":
            self.conv_weight = nn.Parameter(torch.randn(32, 1, 64) * 0.02)
            self.out_proj = nn.Linear(64, 32, bias=False)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _run_block(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "slice":
            return _slice_experts_op(h, self.gate_up_proj, self.down_proj)
        if self.mode == "grouped_mm":
            per = h.size(0) // 4
            offs = torch.arange(1, 5, device=h.device, dtype=torch.int32) * per
            gate, up = _grouped_mm_op(h, self.gate_up_proj, offs).chunk(2, dim=-1)
            return _grouped_mm_op(F.silu(gate) * up, self.down_proj, offs)
        if self.mode == "module_op":
            return self.block(h)
        return _squeeze_view_op(h, self.conv_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        if self.use_checkpoint:
            h_next = checkpoint(self._run_block, h, use_reentrant=self.use_reentrant)
        else:
            h_next = self._run_block(h)
        if self.mode == "reshape":
            return self.out_proj(h_next)
        return self.out_proj(h + h_next)


def _run_composite_cases(rank, world_size, port, mode, use_checkpoint, use_reentrant, grad_accum, async_reduce):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        torch.manual_seed(42)
        model = _CompositeViewModel(mode=mode, use_checkpoint=use_checkpoint, use_reentrant=use_reentrant)
        chunk_size = max(1024, 1024 * world_size)
        plugin = GeminiPlugin(
            chunk_config_dict={world_size: dict(chunk_size=chunk_size, keep_gathered=False)},
            precision="bf16",
            shard_param_frac=1.0,
            enable_gradient_accumulation=grad_accum,
            enable_async_reduce=async_reduce,
            enable_composite_param_op=True,
        )
        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=1e-3)
        model, optimizer, *_ = booster.boost(model, optimizer)

        orig_scatter = Chunk._Chunk__scatter
        scatter_calls = [0]

        def _counted_scatter(self_chunk):
            if not self_chunk.keep_gathered and self_chunk.is_gathered:
                scatter_calls[0] += 1
            return orig_scatter(self_chunk)

        Chunk._Chunk__scatter = _counted_scatter
        try:
            micro_steps = 2 if grad_accum else 1
            for _ in range(2):
                for _ in range(micro_steps):
                    x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
                    loss = model(x).float().pow(2).mean()
                    booster.backward(loss, optimizer)
                optimizer.step()
                optimizer.zero_grad()
            assert scatter_calls[0] > 0, "Expected Chunk.__scatter to run at least once"
        finally:
            Chunk._Chunk__scatter = orig_scatter
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemini requires CUDA")
@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("mode", ["slice", "grouped_mm", "reshape", "module_op"])
def test_composite_param_op_modes(world_size, mode):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA devices")
    if mode == "grouped_mm" and not hasattr(torch, "_grouped_mm"):
        pytest.skip("requires torch._grouped_mm")
    spawn(
        _run_composite_cases,
        world_size,
        mode=mode,
        use_checkpoint=False,
        use_reentrant=False,
        grad_accum=False,
        async_reduce=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemini requires CUDA")
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_composite_param_op_checkpoint(use_reentrant):
    spawn(
        _run_composite_cases,
        1,
        mode="slice",
        use_checkpoint=True,
        use_reentrant=use_reentrant,
        grad_accum=False,
        async_reduce=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemini requires CUDA")
@pytest.mark.parametrize("async_reduce", [False, True])
def test_composite_param_op_grad_accum(async_reduce):
    world_size = 2 if torch.cuda.device_count() >= 2 else 1
    spawn(
        _run_composite_cases,
        world_size,
        mode="slice",
        use_checkpoint=False,
        use_reentrant=False,
        grad_accum=True,
        async_reduce=async_reduce,
    )


def _run_ep_moe_layer_under_gemini(rank, world_size, port, backend_name):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        ep_group = None
        for r in range(world_size):
            g = dist.new_group([r])
            if r == rank:
                ep_group = g
        backend = GroupedMMExperts() if backend_name == "grouped_mm" else ReferenceExperts()

        class _ToyEPModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_proj = nn.Linear(32, 32, bias=False)
                self.gate = nn.Linear(32, 4, bias=False)
                self.moe = EPMoELayer(
                    num_experts=4,
                    hidden_size=32,
                    intermediate_size=16,
                    ep_group=ep_group,
                    experts=backend,
                )
                self.out_proj = nn.Linear(32, 32, bias=False)

            def forward(self, x):
                h = self.in_proj(x)
                logits = self.gate(h)
                probs = F.softmax(logits.float(), dim=-1)
                top_w, top_i = torch.topk(probs, k=2, dim=-1)
                top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(h.dtype)
                return self.out_proj(self.moe(h, top_i, top_w))

        model = _ToyEPModel()
        chunk_size = max(1024, 1024 * world_size)
        plugin = GeminiPlugin(
            chunk_config_dict={world_size: dict(chunk_size=chunk_size, keep_gathered=False)},
            precision="bf16",
            shard_param_frac=1.0,
            enable_composite_param_op=True,
        )
        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=1e-3)
        model, optimizer, *_ = booster.boost(model, optimizer)

        for _ in range(2):
            x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
            loss = model(x).float().pow(2).mean()
            booster.backward(loss, optimizer)
            optimizer.step()
            optimizer.zero_grad()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemini requires CUDA")
@pytest.mark.parametrize("backend_name", ["grouped_mm", "reference"])
def test_ep_moe_layer_experts_under_gemini(backend_name):
    if backend_name == "grouped_mm" and not hasattr(torch, "_grouped_mm"):
        pytest.skip("requires torch._grouped_mm")
    spawn(_run_ep_moe_layer_under_gemini, 1, backend_name=backend_name)


def _run_native_qwen3_moe_multi_impl(rank, world_size, port):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        # Exercise BOTH eager and grouped_mm in the same process to ensure stateless registry isolation.
        for experts_impl in ("eager", "grouped_mm"):
            torch.manual_seed(123)
            config = Qwen3MoeConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                moe_intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=8,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                use_cache=False,
            )
            raw_model = Qwen3MoeForCausalLM(config)
            if hasattr(raw_model, "set_experts_implementation"):
                raw_model.set_experts_implementation(experts_impl)

            chunk_size = max(4096, 4096 * world_size)
            plugin = GeminiPlugin(
                chunk_config_dict={world_size: dict(chunk_size=chunk_size, keep_gathered=False)},
                precision="bf16",
                shard_param_frac=1.0,
                enable_composite_param_op=True,
            )
            booster = Booster(plugin=plugin)
            optimizer = HybridAdam(raw_model.parameters(), lr=1e-4)
            model, optimizer, *_ = booster.boost(raw_model, optimizer)

            assert raw_model.config._experts_implementation == GEMINI_EXPERTS_IMPL_NAME
            for _ in range(2):
                input_ids = torch.randint(0, config.vocab_size, (2, 16), device="cuda")
                out = model(input_ids=input_ids, labels=input_ids)
                booster.backward(out.loss, optimizer)
                optimizer.step()
                optimizer.zero_grad()

            model.remove_hooks()
            assert raw_model.config._experts_implementation == experts_impl
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Gemini requires CUDA")
def test_composite_param_op_native_qwen3_moe_multi_impl():
    pytest.importorskip("transformers")
    from transformers.models import qwen3_moe  # noqa: F401

    world_size = 2 if torch.cuda.device_count() >= 2 else 1
    spawn(_run_native_qwen3_moe_multi_impl, world_size)
