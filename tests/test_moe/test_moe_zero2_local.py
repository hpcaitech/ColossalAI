"""CPU source/optimizer contracts, with explicit accelerator and collective doubles.

These tests do not initialize a process group or validate CUDA/NPU execution.
Selected *complete production definitions* are loaded from their original AST to
avoid unrelated accelerator/platform package initialization on CPU-only hosts.
"""

import ast
import copy
import ctypes
import importlib
import importlib.util
import logging
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from weakref import proxy

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

REPO = Path(__file__).resolve().parents[2]
PLUGIN = "colossalai/booster/plugin/moe_hybrid_parallel_plugin.py"


def _definitions(relative, names, namespace):
    """Load original bodies without executing unrelated module imports."""
    source = REPO / relative
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in nodes} == set(names), f"missing production definitions in {relative}"
    module = ast.Module(body=[*ast.parse("from __future__ import annotations").body, *nodes], type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


class _BaseSpy:
    def _attach_reduction_hook(self):
        self.base_hooks += 1

    def _reduce_grad(self, partition_grad):
        self.base_reductions.append(partition_grad)


def _selector_optimizer():
    namespace = {"HybridParallelZeroOptimizer": _BaseSpy, "torch": torch}
    cls = _definitions(PLUGIN, ["MoeHybridParallelZeroOptimizer"], namespace)["MoeHybridParallelZeroOptimizer"]
    optimizer = object.__new__(cls)
    optimizer.base_hooks = 0
    optimizer.base_reductions = []
    optimizer._partition_grads = True
    optimizer.optim = SimpleNamespace(param_groups=[])
    optimizer.num_param_groups = 0
    optimizer._master_param_groups_of_current_rank = {}
    optimizer.pg_to_bucket_store = {}
    optimizer._add_to_bucket = lambda *args: None
    optimizer._run_reduction = lambda: None
    return optimizer


def test_moe_stage2_does_not_attach_parameter_reduction_hooks():
    optimizer = _selector_optimizer()
    optimizer._attach_reduction_hook()
    assert optimizer.base_hooks == 0, "post-backward ZeRO-2 must not inherit hook-order-dependent reduction"
    optimizer._partition_grads = False
    optimizer._attach_reduction_hook()
    assert optimizer.base_hooks == 1, "the stage-1 implementation must retain its existing hook behavior"


def test_moe_stage2_selects_schedule_and_preserves_stage1_reduction():
    optimizer = _selector_optimizer()
    calls = []
    optimizer._moe_zero2_sync = SimpleNamespace(reduce=lambda *args, **kwargs: calls.append((args, kwargs)))
    optimizer._reduce_grad(True)
    assert len(calls) == 1 and not optimizer.base_reductions
    optimizer._partition_grads = False
    optimizer._reduce_grad(False)
    assert optimizer.base_reductions == [False] and len(calls) == 1


class _ThreadCollectives:
    """CPU threads exchange real tensors at the distributed-operator boundary.

    This is a mathematical collective double, not Gloo, NCCL, HCCL or a test of
    backend transport. Production bucket packing, scaling, stores and optimizer
    updates execute unchanged on either side of this boundary.
    """

    ReduceOp = dist.ReduceOp
    ProcessGroup = dist.ProcessGroup

    def __init__(self, world_size=2, separate_experts=False):
        self.group = dist.ProcessGroup(0, world_size)  # No backend or rendezvous is initialized.
        self.members = {self.group: tuple(range(world_size))}
        self.expert_groups = {rank: self.group for rank in range(world_size)}
        self.ep_group = dist.ProcessGroup(0, 2)
        if separate_experts:
            for offset in (0, 1):
                group = dist.ProcessGroup(0, world_size // 2)
                self.members[group] = tuple(range(offset, world_size, 2))
                for rank in self.members[group]:
                    self.expert_groups[rank] = group
        self.local = threading.local()
        self.condition = threading.Condition()
        self.pending = {}
        self.calls = []
        self.rank_sequences = [{} for _ in range(world_size)]

    def get_world_size(self, group=None):
        return len(self.members[self.group if group is None else group])

    def get_rank(self, group=None):
        return self.members[self.group if group is None else group].index(self.local.rank)

    def get_process_group_ranks(self, group):
        return list(self.members[group])

    def _exchange(self, kind, value, group, op=None):
        group = self.group if group is None else group
        sequences = self.local.sequences
        sequence = sequences.get(group, 0)
        sequences[group] = sequence + 1
        key = (group, sequence)
        with self.condition:
            entry = self.pending.setdefault(key, {"kind": kind, "values": {}})
            assert entry["kind"] == kind, f"collective order differs at {sequence}: {entry['kind']} != {kind}"
            entry["values"][self.local.rank] = value.detach().clone()
            if len(entry["values"]) == len(self.members[group]):
                values = [entry["values"][rank] for rank in self.members[group]]
                assert all(value.shape == values[0].shape for value in values)
                if kind == "all_gather":
                    entry["result"] = values
                elif op == self.ReduceOp.MAX:
                    entry["result"] = torch.stack(values).amax(0)
                else:
                    entry["result"] = torch.stack(values).sum(0)
                self.calls.append((kind, tuple(value.shape), value.dtype))
                self.condition.notify_all()
            deadline = time.monotonic() + 10
            while "result" not in entry:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(f"CPU collective double timed out: {kind} #{sequence}")
                self.condition.wait(remaining)
            return entry["result"]

    def all_reduce(self, tensor, op=None, group=None):
        tensor.copy_(self._exchange("all_reduce", tensor, group, op))

    def all_gather(self, outputs, tensor, group=None):
        values = self._exchange("all_gather", tensor, group)
        for output, value in zip(outputs, values):
            output.copy_(value)

    def all_gather_into_tensor(self, output, tensor, group=None, async_op=False):
        assert not async_op
        output.copy_(torch.cat(self._exchange("all_gather", tensor.flatten(), group)))

    def reduce_scatter_tensor(self, output, tensor, group=None):
        summed = self._exchange("reduce_scatter", tensor, group)
        output.copy_(summed.chunk(self.get_world_size(group))[self.get_rank(group)])

    def run(self, function):
        def worker(rank):
            self.local.rank = rank
            self.local.sequences = self.rank_sequences[rank]
            return function(rank)

        with ThreadPoolExecutor(max_workers=self.get_world_size()) as executor:
            futures = [executor.submit(worker, rank) for rank in range(self.get_world_size())]
            return [future.result(timeout=30) for future in futures]


def _cpu_source_runtime(monkeypatch, *, world_size=2, separate_experts=False):
    """Load real complete optimizer/store definitions; substitute only device/comm boundaries."""
    from colossalai.tensor.moe_tensor import grad_sync
    from colossalai.tensor.moe_tensor.api import is_moe_tensor, is_moe_tensor_ep_fused

    sync = importlib.import_module("colossalai.moe._zero2_sync")
    collectives = _ThreadCollectives(world_size, separate_experts)
    monkeypatch.setattr(sync, "dist", collectives)
    monkeypatch.setattr(grad_sync, "dist", collectives)
    accelerator = SimpleNamespace(
        name="cuda",  # Exercise the existing accelerator-only gate with CPU storage.
        get_current_device=lambda: torch.device("cpu"),
        Stream=lambda: object(),
        current_stream=lambda: object(),
        stream=lambda stream: nullcontext(),
    )
    utility_path = REPO / "colossalai/zero/low_level/_utils.py"
    spec = importlib.util.spec_from_file_location("_zero2_cpu_source_utils", utility_path)
    utilities = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utilities)
    utilities.dist = collectives
    namespace = dict(vars(utilities))
    namespace.update(
        torch=torch,
        nn=nn,
        np=np,
        dist=collectives,
        inf=float("inf"),
        copy=copy,
        ctypes=ctypes,
        partial=partial,
        proxy=proxy,
        contextmanager=contextmanager,
        nullcontext=nullcontext,
        _flatten_dense_tensors=_flatten_dense_tensors,
        _unflatten_dense_tensors=_unflatten_dense_tensors,
        get_accelerator=lambda: accelerator,
        get_dist_logger=lambda: logging.getLogger("zero2_cpu_source_contract"),
        is_moe_tensor=is_moe_tensor,
        is_moe_tensor_ep_fused=is_moe_tensor_ep_fused,
        build_grad_sync_plan=grad_sync.build_grad_sync_plan,
        MoeZero2GradSync=sync.MoeZero2GradSync,
        get_world_size=collectives.get_world_size,
        _MASTER_PARAM_STATE_KEY="_colossalai_master_param",
    )
    definitions = [
        ("colossalai/tensor/d_tensor/api.py", ["is_distributed_tensor", "is_customized_distributed_tensor"]),
        ("colossalai/interface/optimizer.py", ["OptimizerWrapper"]),
        ("colossalai/zero/low_level/bookkeeping/base_store.py", ["BaseStore"]),
        ("colossalai/zero/low_level/bookkeeping/bucket_store.py", ["BucketStore"]),
        ("colossalai/zero/low_level/bookkeeping/gradient_store.py", ["GradientStore"]),
        ("colossalai/zero/low_level/bookkeeping/tensor_bucket.py", ["TensorBucket"]),
        ("colossalai/zero/low_level/low_level_optim.py", ["LowLevelZeroOptimizer"]),
        (
            "colossalai/booster/plugin/hybrid_parallel_plugin.py",
            ["_is_tp_split", "reinitialize_optimizer", "HybridParallelZeroOptimizer"],
        ),
        (PLUGIN, ["_check_moe_zero2_config", "MoeHybridParallelZeroOptimizer"]),
    ]
    for relative, names in definitions:
        _definitions(relative, names, namespace)
    return SimpleNamespace(collectives=collectives, optimizer=namespace["MoeHybridParallelZeroOptimizer"])


class _ConditionalParameters(nn.Module):
    """Whole independent parameters are skipped; the dense branch keeps backward meaningful."""

    def __init__(self, ep_group, scale):
        super().__init__()
        from colossalai.tensor.moe_tensor.api import set_expert_grad_scale, set_moe_tensor_ep_group

        self.dense = nn.Parameter(torch.tensor([0.3, -0.2, 0.7]))
        self.expert_a = nn.Parameter(torch.linspace(-0.4, 0.8, 5))
        self.expert_b = nn.Parameter(torch.linspace(-0.7, 0.2, 7))
        self.never = nn.Parameter(torch.linspace(-0.3, 0.2, 9))
        for parameter in (self.expert_a, self.expert_b, self.never):
            set_moe_tensor_ep_group(parameter, ep_group)
            set_expert_grad_scale(parameter, scale)
        self.stage_manager = None
        self.shared_params = []
        self.shard_config = SimpleNamespace(enable_sequence_parallelism=False, fp8_communication=False)
        self._hook_context = nullcontext

    def loss(self, rank, active, expert_factor):
        output = self.dense.square().sum() * (rank + 1) / 3
        for name in active:
            parameter = getattr(self, name)
            output = output + parameter.square().sum() * (rank + 1) * expert_factor
        return output


def _adam(model):
    # Optimizer groups deliberately interleave dense/expert tensors; odd sizes need padding.
    return torch.optim.AdamW(
        [{"params": [model.expert_a, model.dense]}, {"params": [model.expert_b, model.never]}],
        lr=0.03,
        weight_decay=0.1,
        betas=(0.7, 0.8),
        foreach=False,
    )


def test_tp2_dp2_zero2_sums_shards_and_counts_replicated_grad_once(monkeypatch):
    """Four logical ranks exercise the actual reducer, norm weighting and offloaded AdamW."""
    runtime = _cpu_source_runtime(monkeypatch, world_size=4, separate_experts=True)
    collectives = runtime.collectives

    def make_group(members):
        group = dist.ProcessGroup(0, len(members))
        collectives.members[group] = members
        return group

    tp_rows = [make_group((0, 1)), make_group((2, 3))]
    ep_groups = [make_group((rank,)) for rank in range(4)]
    full_weight = torch.tensor([0.25, -0.5, 0.75, 1.0])
    router = torch.tensor([0.4, -0.1])
    reference = [nn.Parameter(full_weight.clone()), nn.Parameter(router.clone())]
    reference_optimizer = torch.optim.AdamW(reference, lr=0.03, foreach=False)
    # The two examples have multipliers 1 and 3, averaged across the DP dimension.
    (2 * (reference[0].square().sum() + reference[1].square().sum())).backward()
    expected_norm = torch.nn.utils.clip_grad_norm_(reference, max_norm=0.5)
    reference_optimizer.step()

    def run(rank):
        tp_rank, dp_rank = rank % 2, rank // 2
        tp_group, dp_group = tp_rows[dp_rank], collectives.expert_groups[rank]
        model = nn.Module()
        expert = model.expert = nn.Parameter(full_weight.chunk(2)[tp_rank].clone())
        model.router = nn.Parameter(router.clone())
        expert.ep_group, expert.ep_fused = ep_groups[rank], True
        expert.shard_fn = lambda tensor: tensor.chunk(2)[tp_rank]
        # This test never gathers complete experts or writes checkpoints.
        expert.gather_fn = lambda tensor: torch.cat(collectives._exchange("all_gather", tensor, tp_group))
        model.shared_params, model.stage_manager, model._hook_context = [], None, nullcontext
        model.shard_config = SimpleNamespace(
            enable_tensor_parallelism=True,
            tensor_parallel_size=2,
            expert_parallel_size=1,
            tensor_parallel_process_group=tp_group,
            enable_sequence_parallelism=False,
        )
        optimizer = runtime.optimizer(
            torch.optim.AdamW(model.parameters(), lr=0.03, foreach=False),
            model=model,
            use_pipeline=False,
            dp_process_group=dp_group,
            tp_process_group=tp_group,
            pp_process_group=None,
            moe_dp_group=dp_group,
            param_info={},
            partition_grad=True,
            cpu_offload=True,
            clip_grad_norm=0.5,
        )
        loss = (1 + 2 * dp_rank) * (model.expert.square().sum() + model.router.square().sum())
        optimizer.backward(loss)
        optimizer.step()
        assert optimizer._current_grad_norm == pytest.approx(expected_norm.item(), rel=1e-6)
        torch.testing.assert_close(model.expert, reference[0].chunk(2)[tp_rank])
        torch.testing.assert_close(model.router, reference[1])
        for parameter, expected in zip(model.parameters(), (reference[0], reference[1])):
            moment = reference_optimizer.state[expected]["exp_avg"]
            if parameter is model.expert:
                moment = moment.chunk(2)[tp_rank]
            master = optimizer.working_to_master_param[id(parameter)]
            torch.testing.assert_close(optimizer.optim.state[master]["exp_avg"], moment.chunk(2)[dp_rank])

    collectives.run(run)


def _assert_shards(optimizer, model, active, expected_grads=None):
    for name, parameter in model.named_parameters():
        group_id = 0 if name in ("expert_a", "dense") else 1
        shards = optimizer.get_partitioned_gradients_by_param_id(group_id, id(parameter))
        assert len(shards) == int(name in active), f"{name}: missing/unexpected partition (None is not zero)"
        if name in active:
            assert shards[0].numel() == (parameter.numel() + 1) // 2
            if expected_grads is not None:
                expected = expected_grads[name]
                padded = torch.nn.functional.pad(expected.flatten(), (0, expected.numel() % 2))
                rank = optimizer.pid_to_grad_store[id(parameter)].local_rank
                torch.testing.assert_close(shards[0], padded.chunk(2)[rank])


@pytest.mark.parametrize(
    "case,message",
    [
        ("tp_group", "tensor parallelism"),
        ("tp_model_without_group", "tensor parallelism"),
        ("pp_group", "pipeline parallelism"),
        ("pp_manager", "pipeline parallelism"),
        ("sp", "sequence parallelism"),
        ("communication_overlap", "communication overlap"),
        ("allgather_overlap", "all-gather overlap"),
        ("fp8_communication", "FP8"),
        ("fp8_model", "FP8"),
        ("expert_group_outside_dense", "subgroups of the dense DP group"),
    ],
)
def test_direct_optimizer_scope_guard_fails_before_super_or_collectives(monkeypatch, case, message):
    from colossalai.tensor.moe_tensor.api import ExpertGradScale

    runtime = _cpu_source_runtime(monkeypatch)
    model = _ConditionalParameters(runtime.collectives.ep_group, ExpertGradScale.IN_REDUCTION)
    options = dict(
        model=model,
        use_pipeline=False,
        dp_process_group=runtime.collectives.group,
        tp_process_group=None,
        pp_process_group=None,
        moe_dp_group=runtime.collectives.group,
        param_info={},
        partition_grad=True,
        overlap_communication=False,
    )
    if case == "tp_group":
        options["tp_process_group"] = runtime.collectives.group
    elif case == "tp_model_without_group":
        model.shard_config.enable_tensor_parallelism = True
        model.shard_config.tensor_parallel_size = 2
    elif case == "pp_group":
        options["pp_process_group"] = runtime.collectives.group
    elif case == "pp_manager":
        model.stage_manager = SimpleNamespace(stage=0)
    elif case == "sp":
        model.shard_config.enable_sequence_parallelism = True
    elif case == "communication_overlap":
        options["overlap_communication"] = True
    elif case == "allgather_overlap":
        options["overlap_allgather"] = True
    elif case == "fp8_communication":
        model.shard_config.fp8_communication = True
    elif case == "fp8_model":
        model.use_fp8 = True
    elif case == "expert_group_outside_dense":
        expert_group = dist.ProcessGroup(0, 2)
        options["moe_dp_group"] = expert_group
        monkeypatch.setattr(
            runtime.collectives,
            "get_process_group_ranks",
            lambda group: [1, 2] if group is expert_group else [0, 1],
        )

    entered_super = []

    def reject_super(*args, **kwargs):
        entered_super.append(True)
        raise AssertionError("unsupported direct construction reached master/store initialization")

    monkeypatch.setattr(runtime.optimizer.__mro__[1], "__init__", reject_super)
    # Preseed only destructor bookkeeping: no superclass initialization or model
    # transformation is allowed before these direct-constructor checks reject.
    optimizer = object.__new__(runtime.optimizer)
    optimizer.grad_handles = []
    with pytest.raises(ValueError, match=message):
        runtime.optimizer.__init__(optimizer, _adam(model), **options)
    assert not entered_super
    assert runtime.collectives.calls == [], "scope errors must precede metadata/presence handshakes"


@pytest.mark.parametrize("scale_name", ["IN_FORWARD", "IN_REDUCTION"])
@pytest.mark.parametrize("offload", [False, True])
def test_actual_lowlevel_adamw_lifecycle_with_cpu_boundaries(monkeypatch, scale_name, offload):
    """Real initialization, both backward APIs, stores, step, zero_grad and optimizer restore."""
    from colossalai.tensor.moe_tensor.api import ExpertGradScale

    runtime = _cpu_source_runtime(monkeypatch)
    scale = getattr(ExpertGradScale, scale_name)
    reference = _ConditionalParameters(runtime.collectives.group, scale)
    reference_optimizer = _adam(reference)
    models = [_ConditionalParameters(runtime.collectives.group, scale) for _ in range(2)]
    clip = 0.5 if scale_name == "IN_REDUCTION" else 0

    def initialize(rank):
        model = models[rank]
        optimizer = runtime.optimizer(
            _adam(model),
            model=model,
            use_pipeline=False,
            dp_process_group=runtime.collectives.group,
            tp_process_group=None,
            pp_process_group=None,
            moe_dp_group=runtime.collectives.group,
            param_info={},
            partition_grad=True,
            overlap_communication=False,
            cpu_offload=offload,
            reduce_bucket_size=8,
            clip_grad_norm=clip,
        )
        assert optimizer._partition_grads and optimizer.grad_handles == []
        return optimizer

    optimizers = runtime.collectives.run(initialize)
    parameter_ids = [[id(parameter) for parameter in model.parameters()] for model in models]
    initial_values = [[parameter.detach().clone() for parameter in model.parameters()] for model in models]
    runtime.collectives.run(lambda rank: optimizers[rank].step())
    for model, optimizer, values in zip(models, optimizers, initial_values):
        assert not optimizer.optim.state, "step before any backward must not create AdamW moments"
        for parameter, value in zip(model.parameters(), values):
            torch.testing.assert_close(parameter, value)

    def reject_direct_backward(rank):
        optimizer, model = optimizers[rank], models[rank]
        if rank == 0:
            model.loss(rank, (), 1).backward()
        with pytest.raises(RuntimeError, match="backward|another replica"):
            optimizer.step()
        optimizer.zero_grad()

    runtime.collectives.run(reject_direct_backward)
    both = (("expert_a", "expert_b"),) * 2
    absent = ((), ())
    # The mixed/restore stages also cover used→unused and unused→used *within*
    # one accumulation window: the final mask must not erase earlier shards.
    stages = [[both], [(("expert_a",), ("expert_b",)), absent], [absent], [absent, both]]
    for stage, microbatches in enumerate(stages):
        reference_optimizer.zero_grad(set_to_none=True)
        for presence in microbatches:
            for rank, active in enumerate(presence):
                (reference.loss(rank, active, expert_factor=0.5) / 2).backward()
        expected_grads = {name: parameter.grad for name, parameter in reference.named_parameters()}
        active = {name for name, gradient in expected_grads.items() if gradient is not None}

        def backward(rank):
            optimizer, model = optimizers[rank], models[rank]
            optimizer.zero_grad(set_to_none=stage % 2 == 0)
            for microbatch, presence in enumerate(microbatches):
                loss = model.loss(rank, presence[rank], expert_factor=0.5 if scale_name == "IN_FORWARD" else 1)
                if (stage + microbatch) % 2:
                    optimizer.backward_by_grad(loss, torch.ones_like(loss))
                else:
                    optimizer.backward(loss)
            _assert_shards(optimizer, model, active, expected_grads)
            assert all(parameter.grad is None for parameter in model.parameters())
            if stage == 0:
                with pytest.raises(AssertionError, match="ZeRO2|no_sync|partition"):
                    with optimizer.no_sync():
                        optimizer.backward(model.loss(rank, (), 1))
            optimizer.step()
            assert [id(parameter) for parameter in model.parameters()] == parameter_ids[rank]

        runtime.collectives.run(backward)
        if clip:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), clip)
        reference_optimizer.step()
        for model, optimizer in zip(models, optimizers):
            for name, parameter in model.named_parameters():
                expected = dict(reference.named_parameters())[name]
                torch.testing.assert_close(parameter, expected)
                master = optimizer.working_to_master_param[id(parameter)]
                assert master.device.type == "cpu"
                expected_state = reference_optimizer.state[expected]
                state = optimizer.optim.state[master]
                assert set(state) == set(expected_state)
                for key, value in expected_state.items():
                    if key == "step":
                        torch.testing.assert_close(state[key], value)
                    else:
                        padded = torch.nn.functional.pad(value.flatten(), (0, value.numel() % 2))
                        rank = optimizer.pid_to_grad_store[id(parameter)].local_rank
                        torch.testing.assert_close(state[key], padded.chunk(2)[rank])

        if stage == 2:
            # Save while the previously warmed experts are globally inactive.
            snapshots = runtime.collectives.run(lambda rank: optimizers[rank].state_dict())
            model_states = [copy.deepcopy(model.state_dict()) for model in models]
            models = [_ConditionalParameters(runtime.collectives.group, scale) for _ in range(2)]
            for model, state in zip(models, model_states):
                model.load_state_dict(state)
            optimizers = runtime.collectives.run(initialize)
            runtime.collectives.run(lambda rank: optimizers[rank].load_state_dict(snapshots[rank]))
            parameter_ids = [[id(parameter) for parameter in model.parameters()] for model in models]
            assert all(not any(parameter.grad is not None for parameter in model.parameters()) for model in models)

    assert any(kind == "reduce_scatter" for kind, _, _ in runtime.collectives.calls)


def test_ep_reinitialization_prunes_stale_ownership_and_tracks_initially_frozen(monkeypatch):
    from colossalai.tensor.moe_tensor.api import ExpertGradScale

    runtime = _cpu_source_runtime(monkeypatch)
    models = [_ConditionalParameters(runtime.collectives.group, ExpertGradScale.IN_FORWARD) for _ in range(2)]
    for model in models:
        model.never.requires_grad_(False)

    def initialize(rank):
        model = models[rank]
        original = _adam(model)
        stale = nn.Parameter(torch.ones(13))
        original.param_groups[0]["params"].append(stale)
        stale_reference = weakref.ref(stale)
        optimizer = runtime.optimizer(
            original,
            model=model,
            use_pipeline=True,  # EP also uses this legitimate reinitialization path.
            dp_process_group=runtime.collectives.group,
            tp_process_group=None,
            pp_process_group=None,
            moe_dp_group=runtime.collectives.group,
            param_info={},
            partition_grad=True,
            overlap_communication=False,
        )
        return optimizer, stale_reference

    results = runtime.collectives.run(initialize)
    optimizers = [result[0] for result in results]
    assert all(reference() is None for _, reference in results), "pruned nonlocal experts must not be retained"
    for optimizer, model in zip(optimizers, models):
        assert any(parameter is model.never for parameter, _ in optimizer._moe_zero2_sync._tracked)
        assert all(
            parameter is not model.never for group in optimizer._working_param_groups.values() for parameter in group
        )
    models[0].never.requires_grad_(True)

    def reject_changed_ownership(rank):
        with pytest.raises(RuntimeError, match="requires_grad|another replica"):
            optimizers[rank].backward(models[rank].loss(rank, (), 1))

    runtime.collectives.run(reject_changed_ownership)


def test_four_cpu_workers_real_stores_keep_dense_and_expert_replica_scopes_separate(monkeypatch):
    from colossalai.tensor.moe_tensor.api import ExpertGradScale

    runtime = _cpu_source_runtime(monkeypatch, world_size=4, separate_experts=True)
    transport = runtime.collectives
    models = [_ConditionalParameters(transport.ep_group, ExpertGradScale.IN_REDUCTION) for _ in range(4)]
    references = [_ConditionalParameters(transport.ep_group, ExpertGradScale.IN_REDUCTION) for _ in range(2)]
    reference_optimizers = [_adam(model) for model in references]

    def initialize(rank):
        model = models[rank]
        return runtime.optimizer(
            _adam(model),
            model=model,
            use_pipeline=False,
            dp_process_group=transport.group,
            tp_process_group=None,
            pp_process_group=None,
            moe_dp_group=transport.expert_groups[rank],
            param_info={},
            partition_grad=True,
            overlap_communication=False,
            reduce_bucket_size=8,
        )

    optimizers = transport.run(initialize)
    both = ("expert_a", "expert_b")
    stages = [(both,) * 4, (("expert_a",), (), ("expert_b",), ()), ((),) * 4, (both,) * 4]
    for presence in stages:
        for offset, (reference, reference_optimizer) in enumerate(zip(references, reference_optimizers)):
            reference_optimizer.zero_grad(set_to_none=True)
            # Dense is replicated across four workers; each expert across only
            # {0,2} or {1,3}. IN_REDUCTION additionally divides experts by EP=2.
            loss = sum(reference.dense.square().sum() * (rank + 1) / 12 for rank in range(4))
            for rank in (offset, offset + 2):
                for name in presence[rank]:
                    loss = loss + getattr(reference, name).square().sum() * (rank + 1) / 4
            loss.backward()

        def update(rank):
            optimizer, model, reference = optimizers[rank], models[rank], references[rank % 2]
            optimizer.zero_grad()
            optimizer.backward(model.loss(rank, presence[rank], expert_factor=1))
            for name, parameter in model.named_parameters():
                group_id = 0 if name in ("expert_a", "dense") else 1
                shards = optimizer.get_partitioned_gradients_by_param_id(group_id, id(parameter))
                expected = dict(reference.named_parameters())[name].grad
                assert len(shards) == int(expected is not None), f"presence leaked across replica groups: {name}"
                if expected is not None:
                    store = optimizer.pid_to_grad_store[id(parameter)]
                    assert store.world_size == (4 if name == "dense" else 2)
                    padded = torch.nn.functional.pad(expected.flatten(), (0, (-expected.numel()) % store.world_size))
                    torch.testing.assert_close(shards[0], padded.chunk(store.world_size)[store.local_rank])
            optimizer.step()

        transport.run(update)
        for reference_optimizer in reference_optimizers:
            reference_optimizer.step()
        for rank, (model, optimizer) in enumerate(zip(models, optimizers)):
            reference, reference_optimizer = references[rank % 2], reference_optimizers[rank % 2]
            for name, parameter in model.named_parameters():
                expected = dict(reference.named_parameters())[name]
                torch.testing.assert_close(parameter, expected)
                master = optimizer.working_to_master_param[id(parameter)]
                store = optimizer.pid_to_grad_store[id(parameter)]
                state, expected_state = optimizer.optim.state[master], reference_optimizer.state[expected]
                assert set(state) == set(expected_state)
                for key, value in expected_state.items():
                    if key == "step":
                        torch.testing.assert_close(state[key], value)
                    else:
                        padded = torch.nn.functional.pad(value.flatten(), (0, (-value.numel()) % store.world_size))
                        torch.testing.assert_close(state[key], padded.chunk(store.world_size)[store.local_rank])


def test_fused_cold_slice_and_empty_batch_keep_optimizer_presence(monkeypatch):
    """Connected zero gradients must keep AdamW semantics, unlike the conditional model."""
    from colossalai.moe import EPMoELayer, ReferenceExperts

    runtime = _cpu_source_runtime(monkeypatch)

    class FusedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = EPMoELayer(2, 4, 3, experts=ReferenceExperts(), device="cpu", dtype=torch.float32)
            self.dense = nn.Parameter(torch.tensor([0.4]))
            self.stage_manager, self.shared_params = None, []
            self.shard_config = SimpleNamespace(enable_sequence_parallelism=False, fp8_communication=False)
            self._hook_context = nullcontext

        def loss(self, routing):
            count = len(routing)
            tokens = torch.arange(count * 4, dtype=torch.float32).reshape(count, 4) / 10 + 0.2
            indices = torch.tensor(routing, dtype=torch.int64).reshape(count, 1)
            weights = torch.ones(count, 1)
            return self.experts(tokens, indices, weights).sum() + self.dense.square().sum()

    torch.manual_seed(41)
    reference = FusedModel()
    models = [FusedModel(), FusedModel()]
    for model in models:
        model.load_state_dict(reference.state_dict())
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.03, weight_decay=0.1, foreach=False)

    def initialize(rank):
        model = models[rank]
        return runtime.optimizer(
            torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.1, foreach=False),
            model=model,
            use_pipeline=False,
            dp_process_group=runtime.collectives.group,
            tp_process_group=None,
            pp_process_group=None,
            moe_dp_group=runtime.collectives.group,
            param_info={},
            partition_grad=True,
            overlap_communication=False,
            reduce_bucket_size=11,
        )

    optimizers = runtime.collectives.run(initialize)
    for stage, routing in enumerate(([0, 1], [0, 0], [])):
        reference_optimizer.zero_grad(set_to_none=True)
        reference.loss(routing).backward()
        expected = {name: parameter.grad for name, parameter in reference.named_parameters()}
        assert all(gradient is not None for gradient in expected.values())
        if stage:
            assert torch.count_nonzero(expected["experts.gate_up_proj"][1]) == 0
            assert torch.count_nonzero(expected["experts.down_proj"][1]) == 0

        def update(rank):
            model, optimizer = models[rank], optimizers[rank]
            optimizer.zero_grad()
            optimizer.backward(model.loss(routing))
            for name, parameter in model.named_parameters():
                shards = optimizer.get_partitioned_gradients_by_param_id(0, id(parameter))
                assert len(shards) == 1, "connected empty expert tensors still require a gradient partition"
                gradient = expected[name].flatten()
                padded = torch.nn.functional.pad(gradient, (0, gradient.numel() % 2))
                torch.testing.assert_close(shards[0], padded.chunk(2)[rank])
            optimizer.step()

        previous_cold = reference.experts.gate_up_proj[1].detach().clone()
        runtime.collectives.run(update)
        reference_optimizer.step()
        if stage:
            assert not torch.equal(reference.experts.gate_up_proj[1], previous_cold)
        for model, optimizer in zip(models, optimizers):
            for parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter, reference_parameter)
                master = optimizer.working_to_master_param[id(parameter)]
                assert optimizer.optim.state[master]["step"] == stage + 1
