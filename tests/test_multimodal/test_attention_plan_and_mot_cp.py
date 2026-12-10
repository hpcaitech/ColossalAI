"""Tests for VisibilitySpec, PreparedAttentionPlan, MoTLayerDriver and MultiStreamUlyssesContextParallel."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

import colossalai.multimodal as mm
from colossalai.shardformer.layer import attn as attn_mod
from colossalai.utils.distributed import destroy_worker_process_group
from tests.kit.numerics import assert_aligned, run_fwd_bwd


def _eager_masked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask.ndim == 2:
        mask = mask[None, None, :, :]
    elif mask.ndim == 3:
        mask = mask[:, None, :, :]
    valid_rows = mask.any(dim=-1, keepdim=True)
    safe_scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
    safe_scores = torch.where(valid_rows, safe_scores, torch.zeros_like(safe_scores))
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(valid_rows, probs, torch.zeros_like(probs))
    return probs @ v


def test_compile_attention_plan_deduplicates_segments_and_caps_kv_duplication(monkeypatch):
    R = mm.VisibilityRule
    varlen_calls = []
    orig_varlen = attn_mod.ColoAttention.attention_varlen

    def _spy(q, k, v, cq, ckv, mq, mkv, **kw):
        varlen_calls.append((q.shape[0], k.shape[0], kw.get("is_causal", False)))
        return orig_varlen(q, k, v, cq, ckv, mq, mkv, **kw)

    monkeypatch.setattr(attn_mod.ColoAttention, "attention_varlen", staticmethod(_spy))

    # 1) 6 all-FULL segments -> zero-copy full path (0x KV duplication instead of 6.0x).
    all_full = mm.VisibilitySpec((8,) * 6, (8,) * 6, tuple(tuple([R.FULL] * 6) for _ in range(6)))
    plan_full = mm.compile_attention_plan(all_full, device=torch.device("cpu"), backend="sdpa")
    assert plan_full.mode == "full_zero_copy"
    assert plan_full.kv_duplication_ratio == 0.0
    q = torch.randn(2, 2, 48, 8, dtype=torch.float64)
    out = plan_full.execute(q, q, q)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, q, q))
    assert len(varlen_calls) == 0

    # 2) Causal prefix + two contiguous suffix segments sharing identical FULL visibility -> merged into 2 groups.
    prefix_two_suffix = mm.VisibilitySpec(
        q_lengths=(8, 12, 12),
        kv_lengths=(8, 12, 12),
        rules=(
            (R.CAUSAL, R.NONE, R.NONE),
            (R.FULL, R.FULL, R.FULL),
            (R.FULL, R.FULL, R.FULL),
        ),
    )
    plan_merged = mm.compile_attention_plan(prefix_two_suffix, device=torch.device("cpu"), backend="sdpa")
    assert plan_merged.mode == "varlen_merged"
    assert len(plan_merged.merged_groups) == 2
    assert plan_merged.kv_duplication_ratio == pytest.approx((8 + 32) / 32.0)

    # 3) 6-frame block-causal would duplicate KV by 3.5x (> 1.5x cap) -> compiles once into dense_mask.
    block6 = mm.VisibilitySpec(
        q_lengths=(8,) * 6,
        kv_lengths=(8,) * 6,
        rules=tuple(tuple(R.FULL if j <= i else R.NONE for j in range(6)) for i in range(6)),
    )
    plan_capped = mm.compile_attention_plan(block6, device=torch.device("cpu"), backend="sdpa")
    assert plan_capped.mode == "dense_mask"
    assert plan_capped.kv_duplication_ratio == 1.0


@pytest.mark.parametrize("kind", ["rectangular_history", "block_causal", "staircase_diffusion"])
def test_visibility_specs_align_with_fp64_reference_under_numerics_gate(kind):
    R = mm.VisibilityRule
    if kind == "rectangular_history":
        spec = mm.VisibilitySpec(
            q_lengths=(6, 4),
            kv_lengths=(6, 4, 5),
            rules=(
                (R.CAUSAL, R.NONE, R.FULL),
                (R.FULL, R.FULL, R.FULL),
            ),
        )
    elif kind == "block_causal":
        spec = mm.VisibilitySpec(
            q_lengths=(12,),
            kv_lengths=(12,),
            rules=((R.BLOCK_CAUSAL,),),
            block_size=4,
        )
    else:
        spec = mm.VisibilitySpec.block_diffusion_staircase(sequence_length=9, block_size=3)

    g = torch.Generator().manual_seed(17)
    inputs = {
        "q": torch.randn(2, 4, spec.total_q, 16, generator=g, dtype=torch.float64),
        "k": torch.randn(2, 4, spec.total_kv, 16, generator=g, dtype=torch.float64),
        "v": torch.randn(2, 4, spec.total_kv, 16, generator=g, dtype=torch.float64),
    }
    dense_ref_mask = spec.build_dense_mask()
    plan = mm.compile_attention_plan(spec, device=torch.device("cpu"), backend="sdpa")

    truth = run_fwd_bwd(lambda q, k, v: _eager_masked_attention(q, k, v, dense_ref_mask), inputs, torch.float64)
    ref = run_fwd_bwd(lambda q, k, v: _eager_masked_attention(q, k, v, dense_ref_mask), inputs, torch.bfloat16)
    test = run_fwd_bwd(lambda q, k, v: plan.execute(q, k, v), inputs, torch.bfloat16)
    assert_aligned(test, ref, truth)


def test_attention_plan_cache_reuses_plan_across_30_layers_and_recompute():
    cache = mm.AttentionPlanCache(max_entries=16)
    h = torch.randn(2, 4, 6, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.ones(2, 6, 6, dtype=torch.bool)
    mask[0, 0] = False
    x = h
    for _ in range(30):
        plan = cache.get_or_compile(mask, device=h.device, backend="sdpa")
        attn_out = torch.utils.checkpoint.checkpoint(plan.execute, x, x, x, use_reentrant=False)
        x = x + 0.05 * attn_out
    x.sum().backward()
    assert cache.misses == 1
    assert cache.hits == 29
    cache.clear()


class _ExpertTower(nn.Module):
    def __init__(self, hidden: int, num_blocks: int, heads: int = 4, head_dim: int = 8):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.in_embed = nn.Linear(hidden, hidden)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(hidden),
                        "q": nn.Linear(hidden, inner),
                        "k": nn.Linear(hidden, inner),
                        "v": nn.Linear(hidden, inner),
                        "o": nn.Linear(inner, hidden),
                        "norm2": nn.LayerNorm(hidden),
                        "ffn": nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden)),
                    }
                )
                for _ in range(num_blocks)
            ]
        )
        self.cross_k_norm = nn.LayerNorm(head_dim)
        self.out_head = nn.Linear(hidden, hidden)


def _build_three_stream_mot(seed: int = 23):
    torch.manual_seed(seed)
    model = nn.ModuleDict(
        {
            "und": _ExpertTower(hidden=24, num_blocks=3),
            "video": _ExpertTower(hidden=32, num_blocks=4),
            "action": _ExpertTower(hidden=16, num_blocks=4),
        }
    ).to(torch.float64)
    return model


def _run_three_stream_step(model: nn.ModuleDict, raw_inputs, joint_mask: torch.Tensor, cp=None):
    embedded = {name: model[name].in_embed(raw_inputs[name]) for name in ("und", "video", "action")}

    def pre_attn(spec: mm.MoTStreamSpec, blk_idx: int, x: torch.Tensor, _payload):
        blk = spec.expert.blocks[blk_idx]
        h = blk["norm1"](x)
        b, s, _ = h.shape
        q = blk["q"](h).view(b, s, spec.expert.heads, spec.expert.head_dim)
        k = blk["k"](h).view(b, s, spec.expert.heads, spec.expert.head_dim)
        v = blk["v"](h).view(b, s, spec.expert.heads, spec.expert.head_dim)
        return q, k, v, x

    def post_attn(spec: mm.MoTStreamSpec, blk_idx: int, attn_out: torch.Tensor, residual: torch.Tensor, _payload):
        blk = spec.expert.blocks[blk_idx]
        x = residual + blk["o"](attn_out.flatten(2))
        return x + blk["ffn"](blk["norm2"](x))

    streams = [
        mm.MoTStreamSpec(
            "und",
            model["und"],
            layer_index_map=(0, 1, 2, 2),
            insulate_kv_in_joint=True,
            cross_key_transform=lambda _idx, k: model["und"].cross_k_norm(k),
        ),
        mm.MoTStreamSpec("video", model["video"]),
        mm.MoTStreamSpec("action", model["action"]),
    ]
    schedule = mm.LayerCouplingSchedule.hbridge(num_layers=4, bottom_ratio=0.25, top_ratio=0.25)
    driver = mm.MoTLayerDriver(
        streams,
        schedule,
        pre_attn_fn=pre_attn,
        post_attn_fn=post_attn,
        backend="sdpa",
        cp=cp,
        checkpoint_layers=True,
    )
    hidden_out = driver.run(embedded, joint_mask=joint_mask, training=True)
    return {name: model[name].out_head(hidden_out[name]) for name in ("und", "video", "action")}


def _distributed_cp_worker(rank: int, store_uri: str):
    torch.set_num_threads(1)
    try:
        dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _distributed_cp_worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _distributed_cp_worker_body(rank: int):
    # Odd stream lengths (5, 7, 3) intentionally require padding & exact trimming on cp_size=2.
    g = torch.Generator().manual_seed(99)
    raw_inputs = {
        "und": torch.randn(2, 5, 24, generator=g, dtype=torch.float64),
        "video": torch.randn(2, 7, 32, generator=g, dtype=torch.float64),
        "action": torch.randn(2, 3, 16, generator=g, dtype=torch.float64),
    }
    total_s = 5 + 7 + 3
    R = mm.VisibilityRule
    vis_spec = mm.VisibilitySpec(
        q_lengths=(5, 7, 3),
        kv_lengths=(5, 7, 3),
        rules=(
            (R.CAUSAL, R.NONE, R.NONE),
            (R.FULL, R.FULL, R.NONE),
            (R.FULL, R.FULL, R.FULL),
        ),
    )
    joint_mask = vis_spec.build_dense_mask()

    ref_model = _build_three_stream_mot(seed=23)
    cp_model = _build_three_stream_mot(seed=23)

    # Verify action+video loss only: insulated 'und' expert must get ZERO gradients, while 'video' & 'action'
    # match single-rank reference to float64 precision after standard DP*CP mean reduction!
    ref_out = _run_three_stream_step(ref_model, raw_inputs, joint_mask, cp=None)
    ref_loss = ref_out["video"].square().sum() + 0.7 * ref_out["action"].square().sum()
    ref_loss.backward()

    cp_engine = mm.MultiStreamUlyssesContextParallel(dist.group.WORLD)
    cp_out = _run_three_stream_step(cp_model, raw_inputs, joint_mask, cp=cp_engine)
    for name in ("und", "video", "action"):
        torch.testing.assert_close(cp_out[name], ref_out[name], rtol=1e-11, atol=1e-11)

    cp_loss = cp_out["video"].square().sum() + 0.7 * cp_out["action"].square().sum()
    cp_loss.backward()
    for param in cp_model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, group=dist.group.WORLD)
            param.grad.div_(2.0)

    for p_und in cp_model["und"].parameters():
        if p_und.grad is not None:
            assert torch.count_nonzero(p_und.grad) == 0

    for stream_name in ("video", "action"):
        for (p_name, p_cp), (_, p_ref) in zip(
            cp_model[stream_name].named_parameters(), ref_model[stream_name].named_parameters()
        ):
            torch.testing.assert_close(
                p_cp.grad, p_ref.grad, rtol=1e-11, atol=1e-11, msg=f"Gradient mismatch on {stream_name}.{p_name}"
            )

    # Verify head-parallel attention with empty mask rows and masked columns.
    def _attend(q_in, k_in, v_in, m_in):
        plan = mm.compile_attention_plan(m_in, device=q_in.device, backend="sdpa")
        return plan.execute(q_in, k_in, v_in)

    g2 = torch.Generator().manual_seed(41)
    q0 = torch.randn(2, 4, 5, 4, generator=g2, dtype=torch.float64, requires_grad=True)
    k0 = torch.randn(2, 4, 7, 4, generator=g2, dtype=torch.float64, requires_grad=True)
    v0 = torch.randn(2, 4, 7, 4, generator=g2, dtype=torch.float64, requires_grad=True)
    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    v1 = v0.detach().clone().requires_grad_(True)
    hist_mask = torch.ones(2, 5, 7, dtype=torch.bool)
    hist_mask[0, 0] = False
    hist_mask[1, :, -1] = False

    o_ref = _attend(q0, k0, v0, hist_mask)
    o_cp = mm.head_parallel_attention(q1, k1, v1, _attend, attention_mask=hist_mask, process_group=dist.group.WORLD)
    torch.testing.assert_close(o_cp, o_ref, rtol=1e-12, atol=1e-12)
    o_ref.square().sum().backward()
    o_cp.square().sum().backward()
    torch.testing.assert_close(q1.grad, q0.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(k1.grad, k0.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(v1.grad, v0.grad, rtol=1e-12, atol=1e-12)
    assert total_s == 15


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for multi-stream CP tests")
def test_multistream_mot_driver_and_head_cp_equivalence(tmp_path):
    mp.spawn(_distributed_cp_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
