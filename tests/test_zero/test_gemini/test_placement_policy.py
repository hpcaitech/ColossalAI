from types import SimpleNamespace

import pytest
import torch

import colossalai.zero.gemini.placement_policy as placement_policy
from colossalai.zero.gemini.placement_policy import StaticPlacementPolicy


class DummyChunk:
    def __init__(self, chunk_mem, tensors):
        self.chunk_mem = chunk_mem
        self.keep_gathered = False
        self._tensors = tensors

    def get_tensors(self):
        return self._tensors


def test_static_placement_policy_counts_each_chunk_once(monkeypatch):
    # Simulate a CUDA rank so assigned devices are observable on CPU-only hosts.
    monkeypatch.setattr(
        placement_policy,
        "get_accelerator",
        lambda: SimpleNamespace(get_current_device=lambda: torch.device("cuda:0")),
    )

    # Chunk A holds 10 small parameters, chunk B holds 1; both are 100 units.
    p_small = [torch.empty(1) for _ in range(10)]
    p_large = [torch.empty(1)]
    chunk_a = DummyChunk(100, p_small)
    chunk_b = DummyChunk(100, p_large)
    mapping = {**{p: chunk_a for p in p_small}, p_large[0]: chunk_b}
    chunk_manager = SimpleNamespace(get_chunk=lambda p: mapping[p])

    policy = StaticPlacementPolicy(chunk_manager, shard_param_frac=0.8, offload_optim_frac=0.2)
    grads_device_map = {}
    policy.setup_grads_device(p_small + p_large, grads_device_map)

    # True total chunk memory is 200, so 20% kept gathered / offloaded is 40.
    # Counting chunk A once per parameter would inflate the total to 1100.
    assert policy.keep_gathered_chunk_mem == pytest.approx(40.0)
    # Chunks are visited in parameter registration order on every rank:
    # chunk A fills the 40-unit offload budget, chunk B stays on CUDA.
    assert grads_device_map[p_small[0]].type == "cpu"
    assert grads_device_map[p_large[0]].type == "cuda"
