"""Exercise the real ZeRO step and TensorBucket with CPU AdamW and fake collectives.

Only communication and norm reduction are substituted. A collective repeats the
local shard to model identically updated peers; this tests write-back layout,
padding, values and storage ownership, not distributed numerical correctness.
StorageWeakRef observes C++ storage lifetime without retaining the allocation.
These checks are not measurements of CUDA/NPU allocator or throughput.
"""

import gc
import importlib
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from colossalai.zero.low_level.low_level_optim import LowLevelZeroOptimizer

optim_module = importlib.import_module("colossalai.zero.low_level.low_level_optim")
bucket_module = importlib.import_module("colossalai.zero.low_level.bookkeeping.tensor_bucket")


class _StorageProbe:
    def __init__(self, dtype):
        self.dtype = dtype
        self.storages = {}
        self.max_live_elements = 0
        self.collectives = []
        self.handles = []
        self.forbidden_storage = set()

    def watch(self, tensor):
        storage = tensor.untyped_storage()
        key = storage._cdata
        if key not in self.storages:
            self.storages[key] = (StorageWeakRef(storage), tensor.numel())
        self.max_live_elements = max(self.max_live_elements, self.live_elements())

    def live_elements(self):
        return sum(size for reference, size in self.storages.values() if not reference.expired())

    def assert_independent(self, tensor):
        assert (
            tensor.untyped_storage()._cdata not in self.forbidden_storage
        ), "gather input aliases a master/working weight"


class _GradStore:
    local_rank = 1

    def __init__(self):
        self.gradients = []

    def get_partitioned_gradients_by_param_id(self, group_id, parameter_id):
        return self.gradients


class _StepHarness:
    """The real step owns updates and packing; this supplies pre-reduced gradients."""

    step = LowLevelZeroOptimizer.step
    _reused_buffer = LowLevelZeroOptimizer._reused_buffer
    _master_grad_buffer = LowLevelZeroOptimizer._master_grad_buffer
    _working_cast_buffer = LowLevelZeroOptimizer._working_cast_buffer
    _multi_tensor_copy = LowLevelZeroOptimizer._multi_tensor_copy
    _unscale_and_clip_grads = LowLevelZeroOptimizer._unscale_and_clip_grads

    def __init__(
        self,
        stage,
        *,
        offload=True,
        overlap=False,
        dtype=torch.bfloat16,
        master_weights=True,
        offload_writeback_cache=True,
        allgather_bucket_size=None,
        reuse_fp32_grad=False,
    ):
        self.require_grad_sync = True
        self.mixed_precision_mixin = None
        self._clip_grad_norm = 0.0
        self._partition_grads = stage == 2
        self._master_weights = master_weights
        self._cpu_offload = offload
        self._overlap_allgather = overlap
        self._offload_writeback_cache = offload_writeback_cache
        self._allgather_bucket_size = allgather_bucket_size
        self._reuse_fp32_grad = reuse_fp32_grad
        self._ordered_config = None
        self._fp8_communication = False
        self._dtype = dtype
        self._master_grad_buffers = {}
        self._working_cast_buffers = {}
        self.world_size = 2
        self.bucket_size = 8
        self.group = object()
        # Local shard sizes: 3, 8 (exact bucket), 18 (oversized), 1 (unused), 4.
        self.sizes = [5, 16, 35, 1, 8]
        self.working, self.masters, self.padded = [], [], []
        self.references, self.stores = [], []
        for size in self.sizes:
            padded_size = math.ceil(size / self.world_size) * self.world_size
            padded = torch.linspace(0.25, 0.75, padded_size).to(dtype)
            padded[size:] = 0
            working = torch.nn.Parameter(padded[:size])
            shard = padded.chunk(self.world_size)[1].detach().clone()
            master = torch.nn.Parameter(shard.float() if master_weights else shard)
            self.working.append(working)
            self.padded.append(padded)
            self.masters.append(master)
            self.references.append(torch.nn.Parameter(master.detach().clone()))
            self.stores.append(_GradStore())
        self._working_param_groups = {0: self.working[:2], 1: self.working[2:]}
        self._master_param_groups_of_current_rank = {0: self.masters[:2], 1: self.masters[2:]}
        self._working_param_to_padded_working_param = dict(zip(self.working, self.padded))
        self.param_to_pg = {parameter: self.group for parameter in self.working}
        self.pid_to_grad_store = {id(parameter): store for parameter, store in zip(self.working, self.stores)}
        self.pg_to_param_list = {self.group: self.working}
        self.pg_to_bucket_store = {self.group: SimpleNamespace(reduce_bucket_size=self.bucket_size)}
        self.optim = self._optimizer(self.masters)
        self.reference_optim = self._optimizer(self.references)

    @staticmethod
    def _optimizer(parameters):
        return torch.optim.AdamW(
            [{"params": parameters[:2], "lr": 0.003}, {"params": parameters[2:], "lr": 0.005}],
            weight_decay=0.01,
            foreach=False,
        )

    @property
    def num_param_groups(self):
        return len(self._working_param_groups)

    def _compute_grad_norm(self, gradients, norm_type=2, weights=None):
        # The norm algorithm has separate contract/device tests; clipping is disabled here.
        return math.sqrt(sum(float(gradient.float().square().sum()) for gradient in gradients))

    def _grad_norm_weight(self, gradient):
        return 1.0

    def prepare(self, step, *, all_unused=False):
        self.reference_optim.zero_grad(set_to_none=True)
        for index, (master, reference, store) in enumerate(zip(self.masters, self.references, self.stores)):
            if all_unused or index == 3:
                store.gradients = []
                reference.grad = None
                continue
            grad_dtype = torch.float32 if self._reuse_fp32_grad else self._dtype
            local = torch.linspace(-0.2, 0.3, master.numel()).add(step * 0.025).to(grad_dtype)
            padding = self.padded[index].numel() - self.sizes[index]
            if padding:
                local[-padding:] = 0
            # Stage 1 must choose local_rank=1; stage 2 receives only its local shard.
            store.gradients = [local] if self._partition_grads else [torch.full_like(local, 7.0), local]
            reference.grad = local.to(reference.dtype).clone()

    def check_update(self):
        self.reference_optim.step()
        for index, (master, reference, working) in enumerate(zip(self.masters, self.references, self.working)):
            assert torch.equal(master, reference), f"AdamW master update differs for parameter {index}"
            if index == 3:  # Globally unused parameter has neither optimizer state nor a write-back.
                assert master not in self.optim.state
                continue
            expected_padded = reference.detach().to(self._dtype).repeat(self.world_size)
            assert torch.equal(self.padded[index], expected_padded)
            assert torch.equal(working, expected_padded[: self.sizes[index]])
            actual_state = self.optim.state[master]
            expected_state = self.reference_optim.state[reference]
            assert actual_state.keys() == expected_state.keys()
            for key, expected in expected_state.items():
                actual = actual_state[key]
                if isinstance(expected, torch.Tensor):
                    assert actual.dtype == expected.dtype and torch.equal(actual, expected), (index, key)
                else:
                    assert actual == expected, (index, key)
        for group_id, parameters in self._master_param_groups_of_current_rank.items():
            assert [id(parameter) for parameter in self.optim.param_groups[group_id]["params"]] == [
                id(parameter) for parameter in parameters
            ]


def _install_collectives(monkeypatch, harness, probe):
    real_empty = torch.empty
    real_add = bucket_module.TensorBucket.add_to_bucket
    probe.forbidden_storage = {tensor.untyped_storage()._cdata for tensor in harness.masters + harness.working}

    def tracked_empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        caller = sys._getframe(1)
        if caller.f_code.co_filename == optim_module.__file__ and tensor.dtype == probe.dtype:
            probe.watch(tensor)
        return tensor

    def add(bucket, tensor, *args, **kwargs):
        probe.assert_independent(tensor)
        return real_add(bucket, tensor, *args, **kwargs)

    def gather(kind, output, tensor, group, async_op=False):
        assert group is harness.group
        probe.assert_independent(tensor)
        probe.collectives.append((kind, tensor.numel(), async_op))
        output.copy_(tensor.repeat(harness.world_size))
        if async_op:
            handle = SimpleNamespace(wait=lambda: None)
            probe.handles.append(handle)
            return handle

    monkeypatch.setattr(torch, "empty", tracked_empty)
    monkeypatch.setattr(bucket_module.TensorBucket, "add_to_bucket", add)
    monkeypatch.setattr(bucket_module.dist, "get_world_size", lambda group: harness.world_size)
    monkeypatch.setattr(
        bucket_module, "all_gather_into_flat_tensor_nd", lambda *args, **kwargs: gather("bucket", *args, **kwargs)
    )
    monkeypatch.setattr(
        optim_module, "all_gather_into_flat_tensor_nd", lambda *args, **kwargs: gather("direct", *args, **kwargs)
    )
    monkeypatch.setattr(optim_module, "set_all_gather_handle", lambda working, handle: None)


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_offloaded_sync_step_updates_and_releases_cast_storage(monkeypatch, stage, dtype):
    harness = _StepHarness(stage, dtype=dtype, offload_writeback_cache=False)
    probe = _StorageProbe(dtype)
    _install_collectives(monkeypatch, harness, probe)
    live_after_steps = []
    for step in range(1, 4):
        harness.prepare(step)
        harness.step()
        harness.check_update()
        gc.collect()
        live_after_steps.append(probe.live_elements())

    assert live_after_steps == [0, 0, 0], "write-back cast storages survive into subsequent backwards"
    assert len(probe.storages) == 3 * 4, "each step needs independent temporary casts for its four active parameters"
    assert probe.max_live_elements <= harness.bucket_size + 18, "casts accumulated for the entire parameter set"
    assert (
        probe.collectives
        == [("bucket", 3, False), ("direct", 18, False), ("bucket", 8, False), ("bucket", 4, False)] * 3
    )
    assert len(harness._master_grad_buffers) == 4
    assert all(
        buffer.device.type == "cpu" and buffer.dtype == torch.float32
        for buffer in harness._master_grad_buffers.values()
    )


@pytest.mark.parametrize("stage", [1, 2])
def test_all_unused_parameters_leave_empty_buckets_and_no_casts(monkeypatch, stage):
    harness = _StepHarness(stage, offload_writeback_cache=False)
    probe = _StorageProbe(harness._dtype)
    _install_collectives(monkeypatch, harness, probe)
    before = [parameter.detach().clone() for parameter in harness.masters]
    for step in range(1, 4):
        harness.prepare(step, all_unused=True)
        harness.step()
    assert all(torch.equal(old, current) for old, current in zip(before, harness.masters))
    assert not harness.optim.state and not probe.storages and not probe.collectives
    assert all(bucket.is_empty() for bucket in harness.pg_to_tensor_bucket.values())


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("offload,overlap", [(False, False), (True, True), (False, True), (True, False)])
def test_other_configurations_keep_reused_storage_and_updates(monkeypatch, stage, offload, overlap):
    harness = _StepHarness(stage, offload=offload, overlap=overlap)
    probe = _StorageProbe(harness._dtype)
    _install_collectives(monkeypatch, harness, probe)
    identities = None
    for step in range(1, 4):
        harness.prepare(step)
        harness.step()
        harness.check_update()
        gc.collect()
        current = {key: tensor.untyped_storage()._cdata for key, tensor in harness._working_cast_buffers.items()}
        if identities is None:
            identities = current
        assert current == identities and len(current) == 4
        assert probe.live_elements() == 33
    assert len(probe.storages) == 4
    assert all(call[2] is overlap for call in probe.collectives)


def test_uncached_writeback_is_independent_when_master_dtype_and_device_match(monkeypatch):
    harness = _StepHarness(2, master_weights=False, offload_writeback_cache=False)
    probe = _StorageProbe(harness._dtype)
    _install_collectives(monkeypatch, harness, probe)
    for step in range(1, 4):
        harness.prepare(step)
        harness.step()
        harness.check_update()
    gc.collect()
    assert probe.live_elements() == 0 and len(probe.storages) == 12


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("allgather_bucket_size", [4, 32])
def test_writeback_policy_composes_with_fp32_grad_reuse_and_independent_gather_bucket(
    monkeypatch, cache, allgather_bucket_size
):
    harness = _StepHarness(
        2,
        offload_writeback_cache=cache,
        allgather_bucket_size=allgather_bucket_size,
        reuse_fp32_grad=True,
    )
    probe = _StorageProbe(harness._dtype)
    _install_collectives(monkeypatch, harness, probe)
    for step in range(1, 4):
        harness.prepare(step)
        harness.step()
        harness.check_update()
        gc.collect()
        assert not harness._master_grad_buffers, "compatible FP32 gradients should retain upstream reuse"
        assert all(bucket.max_size == allgather_bucket_size for bucket in harness.pg_to_tensor_bucket.values())
        assert probe.live_elements() == (33 if cache else 0)
    # Changing the gather limit must change packing independently of the reduce limit (8).
    direct_sizes = [size for kind, size, _ in probe.collectives if kind == "direct"]
    assert direct_sizes == ([8, 18] * 3 if allgather_bucket_size == 4 else [])


@pytest.mark.parametrize("cpu_offload,overlap_allgather", [(False, False), (False, True), (True, True)])
def test_uncached_writeback_rejects_unsupported_configuration_before_device_setup(
    monkeypatch, cpu_offload, overlap_allgather
):
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([parameter])

    def unexpected_device_or_group_access(*args, **kwargs):
        pytest.fail("unsupported write-back mode reached device or process-group initialization")

    monkeypatch.setattr(optim_module, "get_accelerator", unexpected_device_or_group_access)
    monkeypatch.setattr(optim_module.dist, "get_world_size", unexpected_device_or_group_access)
    monkeypatch.setattr(optim_module.dist, "get_rank", unexpected_device_or_group_access)
    with pytest.raises(ValueError, match="offload_writeback_cache"):
        LowLevelZeroOptimizer(
            optimizer,
            offload_writeback_cache=False,
            cpu_offload=cpu_offload,
            overlap_allgather=overlap_allgather,
        )
