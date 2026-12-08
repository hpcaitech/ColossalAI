from types import SimpleNamespace

import pytest
import torch

import colossalai.zero.gemini.placement_policy as placement_policy
from colossalai.zero.gemini.placement_policy import StaticPlacementPolicy

CUDA = torch.device("cuda:0")


class _DummyChunk:
    def __init__(self, chunk_mem: int, num_tensors: int) -> None:
        self.chunk_mem = chunk_mem
        self.keep_gathered = False
        self._tensors = [torch.empty(1) for _ in range(num_tensors)]

    def get_tensors(self):
        return self._tensors


@pytest.fixture
def fake_cuda(monkeypatch):
    # Report a CUDA device so the policy's choices are visible on CPU-only hosts.
    accelerator = SimpleNamespace(get_current_device=lambda: CUDA)
    monkeypatch.setattr(placement_policy, "get_accelerator", lambda: accelerator)


def _setup(chunks, params, **fracs):
    mapping = {p: chunk for chunk in chunks for p in chunk.get_tensors()}
    chunk_manager = SimpleNamespace(get_chunk=lambda p: mapping[p])
    policy = StaticPlacementPolicy(chunk_manager, **fracs)
    grads_device_map = {}
    policy.setup_grads_device(params, grads_device_map)
    return policy, [grads_device_map[chunk.get_tensors()[0]] for chunk in chunks]


def test_static_policy_counts_each_chunk_once(fake_cuda):
    # Chunk A holds 10 params and chunk B holds 1, 200 units in total.
    chunk_a, chunk_b = _DummyChunk(100, 10), _DummyChunk(100, 1)
    params = chunk_a.get_tensors() + chunk_b.get_tensors()

    policy, devices = _setup([chunk_a, chunk_b], params, shard_param_frac=0.8, offload_optim_frac=0.2)

    assert policy.keep_gathered_chunk_mem == pytest.approx(200 * 0.2)
    assert policy.keep_cuda_chunk_mem == pytest.approx(200)
    # Offloading 20% of 200 needs only the first chunk on CPU.
    assert devices == [torch.device("cpu"), CUDA]


@pytest.mark.parametrize("reverse", [False, True])
def test_static_policy_offloads_chunks_in_param_order(fake_cuda, reverse):
    chunks = [_DummyChunk(100, 1) for _ in range(4)]
    if reverse:
        chunks.reverse()
    params = [p for chunk in chunks for p in chunk.get_tensors()]

    _, devices = _setup(chunks, params, offload_optim_frac=0.5)

    # The first half of the chunks, in param order, is offloaded on every rank.
    assert devices == [torch.device("cpu")] * 2 + [CUDA] * 2
