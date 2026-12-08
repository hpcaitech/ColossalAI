"""CPU unit tests for StaticPlacementPolicy chunk memory accounting and deterministic ordering."""

from types import SimpleNamespace

import pytest
import torch

import colossalai.zero.gemini.placement_policy as placement_policy
from colossalai.zero.gemini.placement_policy import StaticPlacementPolicy


class _DummyChunk:
    def __init__(self, mem, tensors, keep_gathered=False, hash_value=None):
        self.chunk_mem = mem
        self.keep_gathered = keep_gathered
        self._tensors = list(tensors)
        self._hash_value = id(self) if hash_value is None else hash_value

    def get_tensors(self):
        return self._tensors

    def __hash__(self):
        return self._hash_value

    def __eq__(self, other):
        return self is other


def _mock_cuda_accelerator(monkeypatch):
    monkeypatch.setattr(
        placement_policy,
        "get_accelerator",
        lambda: SimpleNamespace(get_current_device=lambda: torch.device("cuda:0")),
    )


def _make_chunk_manager(chunks):
    mapping = {p: chunk for chunk in chunks for p in chunk.get_tensors()}
    released = []
    moved = []

    def release_chunk(chunk):
        released.append(chunk)

    def move_chunk(chunk, device):
        moved.append((chunk, device))

    cm = SimpleNamespace(
        get_chunk=lambda p: mapping[p],
        release_chunk=release_chunk,
        move_chunk=move_chunk,
    )
    return cm, released, moved


def test_setup_grads_device_deduplicates_chunk_mem_across_parameters(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    p_small = [torch.empty(1) for _ in range(10)]
    p_large = [torch.empty(1)]
    chunk_a = _DummyChunk(100, p_small)
    chunk_b = _DummyChunk(100, p_large)
    cm, _, _ = _make_chunk_manager([chunk_a, chunk_b])

    policy = StaticPlacementPolicy(cm, shard_param_frac=0.8, offload_optim_frac=0.2)
    grads_dev = {}
    policy.setup_grads_device(p_small + p_large, grads_dev)

    assert policy.keep_gathered_chunk_mem == pytest.approx(40.0)
    assert policy.keep_cuda_chunk_mem == pytest.approx(200.0)
    assert all(grads_dev[p].type == "cpu" for p in p_small)
    assert grads_dev[p_large[0]] == torch.device("cuda:0")


def test_setup_grads_device_deterministic_across_chunk_hashes(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    chunk_sizes = [100, 300, 100, 200, 100, 200]
    param_counts = [4, 2, 5, 1, 3, 2]
    hash_permutations = [
        [1, 2, 3, 4, 5, 6],
        [6, 5, 4, 3, 2, 1],
        [9001, 7, 42000, 13, 888, 3],
        [17, 99991, 2, 500, 12345, 4],
    ]

    set_orders = set()
    placements = []
    thresholds = []
    for hashes in hash_permutations:
        chunks = [
            _DummyChunk(mem, [torch.empty(1) for _ in range(count)], hash_value=h)
            for mem, count, h in zip(chunk_sizes, param_counts, hashes)
        ]
        params = [p for chunk in chunks for p in chunk.get_tensors()]
        index_by_chunk = {chunk: idx for idx, chunk in enumerate(chunks)}
        set_orders.add(tuple(index_by_chunk[c] for c in set(chunks)))

        cm, _, _ = _make_chunk_manager(chunks)
        policy = StaticPlacementPolicy(cm, shard_param_frac=0.6, offload_optim_frac=0.35)
        grads_dev = {}
        policy.setup_grads_device(params, grads_dev)

        chunk_devices = [grads_dev[chunk.get_tensors()[0]].type for chunk in chunks]
        for chunk, dev_type in zip(chunks, chunk_devices):
            assert all(grads_dev[p].type == dev_type for p in chunk.get_tensors())
        placements.append(chunk_devices)
        thresholds.append((policy.keep_gathered_chunk_mem, policy.keep_cuda_chunk_mem))

    # Verify the chosen hashes genuinely vary Python set iteration order.
    assert len(set_orders) > 1
    expected = ["cpu", "cpu", "cuda", "cuda", "cuda", "cuda"]
    assert all(placement == expected for placement in placements)
    assert all(keep_g == pytest.approx(400.0) and keep_c == pytest.approx(1000.0) for keep_g, keep_c in thresholds)


def test_setup_grads_device_preserves_first_seen_order_for_interleaved_params(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    a0, a1 = torch.empty(1), torch.empty(1)
    b0, b1 = torch.empty(1), torch.empty(1)
    c0 = torch.empty(1)
    chunk_a = _DummyChunk(100, [a0, a1], hash_value=300)
    chunk_b = _DummyChunk(100, [b0, b1], hash_value=200)
    chunk_c = _DummyChunk(100, [c0], hash_value=100)
    cm, _, _ = _make_chunk_manager([chunk_a, chunk_b, chunk_c])

    policy = StaticPlacementPolicy(cm, shard_param_frac=1.0, offload_optim_frac=0.25)
    grads_dev = {}
    policy.setup_grads_device([a0, b0, a1, c0, b1], grads_dev)

    assert [grads_dev[t].type for t in (a0, a1, b0, b1, c0)] == ["cpu", "cpu", "cuda", "cuda", "cuda"]


def test_setup_grads_device_skips_keep_gathered_chunks_for_offload_budget(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    c0 = _DummyChunk(100, [torch.empty(1) for _ in range(3)], keep_gathered=True)
    c1 = _DummyChunk(100, [torch.empty(1) for _ in range(2)], keep_gathered=False)
    c2 = _DummyChunk(100, [torch.empty(1) for _ in range(2)], keep_gathered=False)
    cm, _, _ = _make_chunk_manager([c0, c1, c2])
    params = [p for c in (c0, c1, c2) for p in c.get_tensors()]

    policy = StaticPlacementPolicy(cm, shard_param_frac=1.0, offload_optim_frac=0.25)
    grads_dev = {}
    policy.setup_grads_device(params, grads_dev)

    assert [grads_dev[c.get_tensors()[0]].type for c in (c0, c1, c2)] == ["cuda", "cpu", "cuda"]


@pytest.mark.parametrize(
    ("shard_frac", "optim_frac", "param_frac", "expected_dev", "expected_keep_gathered", "expected_keep_cuda"),
    [
        (1.0, 0.0, 0.0, "cuda", 0.0, 300.0),
        (1.0, 1.0, 0.0, "cpu", 0.0, 300.0),
        (1.0, 1.0, 1.0, "cpu", 0.0, 0.0),
        (0.0, 0.0, 0.0, "cuda", 300.0, 300.0),
    ],
)
def test_setup_grads_device_endpoint_ratios(
    monkeypatch, shard_frac, optim_frac, param_frac, expected_dev, expected_keep_gathered, expected_keep_cuda
):
    _mock_cuda_accelerator(monkeypatch)
    chunks = [_DummyChunk(100, [torch.empty(1) for _ in range(4)]) for _ in range(3)]
    params = [p for c in chunks for p in c.get_tensors()]
    cm, _, _ = _make_chunk_manager(chunks)

    policy = StaticPlacementPolicy(
        cm, shard_param_frac=shard_frac, offload_optim_frac=optim_frac, offload_param_frac=param_frac
    )
    grads_dev = {}
    policy.setup_grads_device(params, grads_dev)

    assert all(grads_dev[p].type == expected_dev for p in params)
    assert policy.keep_gathered_chunk_mem == pytest.approx(expected_keep_gathered)
    assert policy.keep_cuda_chunk_mem == pytest.approx(expected_keep_cuda)


def test_setup_grads_device_empty_params(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    cm, _, _ = _make_chunk_manager([])
    policy = StaticPlacementPolicy(cm, shard_param_frac=0.5, offload_optim_frac=0.5)
    grads_dev = {}
    policy.setup_grads_device([], grads_dev)

    assert grads_dev == {}
    assert policy.keep_gathered_chunk_mem == pytest.approx(0.0)
    assert policy.keep_cuda_chunk_mem == pytest.approx(0.0)


def test_evict_tensors_shards_fraction_with_deduplicated_budget(monkeypatch):
    _mock_cuda_accelerator(monkeypatch)
    c0 = _DummyChunk(100, [torch.empty(1) for _ in range(10)])
    c1 = _DummyChunk(100, [torch.empty(1)])
    c2 = _DummyChunk(100, [torch.empty(1)])
    c3 = _DummyChunk(100, [torch.empty(1)])
    chunks = [c0, c1, c2, c3]
    params = [p for c in chunks for p in c.get_tensors()]
    cm, released, moved = _make_chunk_manager(chunks)

    policy = StaticPlacementPolicy(cm, shard_param_frac=0.5, offload_optim_frac=0.0)
    grads_dev = {}
    policy.setup_grads_device(params, grads_dev)
    assert policy.keep_gathered_chunk_mem == pytest.approx(200.0)

    policy.evict_tensors(chunks)
    assert released == [c0, c1]
    assert moved == []
