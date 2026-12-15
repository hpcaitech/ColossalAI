"""CloudRobo attention policy regression tests."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.utils.distributed import destroy_worker_process_group
from examples.worldmodel.cloudrobo_wm.policy import CloudRoboAttentionPolicy


def test_cloudrobo_policy_caches_plan_across_30_layers_and_recompute():
    class MultiLayerMoT(nn.Module):
        attn_mode = "sdpa"
        num_heads = 4
        attn_head_dim = 8
        mot_checkpoint_mixed_attn = True
        checkpoint_full_layers = False

        def _mixed_attention(self, q, k, v, attention_mask=None):
            raise AssertionError("Policy must replace _mixed_attention")

        def forward(self, x, mask):
            for _ in range(30):
                x = x + 0.05 * self._mixed_attention(x, x, x, mask)
            return x

    root = nn.Module()
    root.mot = MultiLayerMoT()
    policy = CloudRoboAttentionPolicy("sdpa")
    root, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(root, policy=policy)

    x = torch.randn(2, 6, 32, dtype=torch.float64, requires_grad=True)
    mask = torch.ones(2, 6, 6, dtype=torch.bool)
    mask[0, 0] = False
    out = root.mot(x, mask)
    out.sum().backward()
    assert policy.plan_cache.misses == 1
    assert policy.plan_cache.hits == 29
    policy.clear_plan_cache()


def _policy_cp_worker(rank, store_uri):
    torch.set_num_threads(1)
    try:
        dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _policy_cp_worker_body()
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _policy_cp_worker_body():
    # Also verify CloudRoboAttentionPolicy drop-in head_parallel_attention on 2 ranks with empty mask rows.
    class TinyMoT(nn.Module):
        attn_mode = "sdpa"
        num_heads = 4
        attn_head_dim = 4
        mot_checkpoint_mixed_attn = True
        checkpoint_full_layers = False

        def _mixed_attention(self, q, k, v, attention_mask=None):
            raise AssertionError("Replaced by policy")

        def forward(self, q, k, v, mask):
            return self._mixed_attention(q, k, v, mask)

    m_ref = nn.Module()
    m_ref.mot = TinyMoT()
    m_ref, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(
        m_ref, policy=CloudRoboAttentionPolicy("sdpa")
    )
    m_cp = nn.Module()
    m_cp.mot = TinyMoT()
    m_cp, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(
        m_cp, policy=CloudRoboAttentionPolicy("sdpa", cp_group=dist.group.WORLD)
    )

    g2 = torch.Generator().manual_seed(41)
    q0 = torch.randn(2, 5, 16, generator=g2, dtype=torch.float64, requires_grad=True)
    k0 = torch.randn(2, 7, 16, generator=g2, dtype=torch.float64, requires_grad=True)
    v0 = torch.randn(2, 7, 16, generator=g2, dtype=torch.float64, requires_grad=True)
    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    v1 = v0.detach().clone().requires_grad_(True)
    hist_mask = torch.ones(2, 5, 7, dtype=torch.bool)
    hist_mask[0, 0] = False
    hist_mask[1, :, -1] = False

    o_ref = m_ref.mot(q0, k0, v0, hist_mask)
    o_cp = m_cp.mot(q1, k1, v1, hist_mask)
    torch.testing.assert_close(o_cp, o_ref, rtol=1e-12, atol=1e-12)
    o_ref.square().sum().backward()
    o_cp.square().sum().backward()
    torch.testing.assert_close(q1.grad, q0.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(k1.grad, k0.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(v1.grad, v0.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for context parallel tests")
def test_cloudrobo_policy_head_cp_equivalence(tmp_path):
    mp.spawn(_policy_cp_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
