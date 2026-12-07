"""CPU contracts for the MoE ZeRO-2 scheduler; collective boundaries are explicit doubles."""

from collections import deque

import pytest
import torch

import colossalai.moe._zero2_sync as schedule_module
from colossalai.moe._zero2_sync import MoeZero2GradSync


class _Group:
    pass


class _Collectives:
    def __init__(self, monkeypatch):
        self.events = []
        self.reductions = deque()
        self.bad_metadata = {}
        self.packets = []
        self.peer_packets = {}
        monkeypatch.setattr(schedule_module.dist, "get_world_size", lambda group: 2)
        monkeypatch.setattr(schedule_module.dist, "all_gather", self.all_gather)
        monkeypatch.setattr(schedule_module.dist, "all_reduce", self.all_reduce)

    def all_gather(self, outputs, value, group):
        assert value.dtype == torch.int32 and tuple(value.shape) == (33,)
        self.events.append(("metadata", group))
        self.packets.append(value.clone())
        for output in outputs:
            output.copy_(value)
        if group in self.peer_packets:
            outputs[-1].copy_(self.peer_packets[group])
        if group in self.bad_metadata:
            outputs[-1][self.bad_metadata[group]] ^= 1

    def all_reduce(self, value, op, group):
        assert op == torch.distributed.ReduceOp.MAX and value.dtype == torch.int32
        self.events.append(("max", group, value.numel()))
        if self.reductions:
            expected_group, remote = self.reductions.popleft()
            assert group is expected_group
            if remote is not None:
                remote = torch.tensor(remote, dtype=value.dtype, device=value.device)
                assert remote.shape == value.shape
                value.copy_(torch.maximum(value, remote))


@pytest.fixture
def collectives(monkeypatch):
    return _Collectives(monkeypatch)


def _parameter(value=1.0, *, requires_grad=True):
    return torch.nn.Parameter(torch.tensor([float(value)]), requires_grad=requires_grad)


def test_tp_coordinate_part_of_dp_schema_and_invalidity_reaches_other_column(monkeypatch, collectives):
    dp, tp = _Group(), _Group()
    parameter = _parameter()
    arguments = ({0: [parameter]}, {parameter: dp}, [("weight", parameter)], [dp])
    monkeypatch.setattr(schedule_module.dist, "get_rank", lambda group: 0)
    scheduler = MoeZero2GradSync(*arguments, tp_group=tp)
    collectives.reductions.extend([(dp, None), (tp, [1])])
    with pytest.raises(RuntimeError, match="another replica"):
        scheduler.validate()
    collectives.peer_packets[dp] = collectives.packets[0]
    monkeypatch.setattr(schedule_module.dist, "get_rank", lambda group: 1)
    with pytest.raises(RuntimeError, match="replicas disagree"):
        MoeZero2GradSync(*arguments, tp_group=tp)


def _callbacks(events, pending):
    def assert_empty():
        assert not pending
        events.append(("empty",))

    def add(parameter, group_id):
        assert parameter.grad is not None
        pending.append(parameter)
        events.append(("add", parameter, group_id, parameter.grad.clone()))

    def flush():
        events.append(("flush",))
        for parameter in pending:
            parameter.grad = None
        pending.clear()

    return add, flush, assert_empty


def test_fixed_group_order_masks_and_flush_boundaries(collectives):
    dense, experts = _Group(), _Group()
    router, expert, unused, zero = [_parameter(index) for index in range(4)]
    # Optimizer order deliberately interleaves semantic replica groups.
    working = {0: [expert, router], 1: [unused, zero]}
    mapping = {router: dense, expert: experts, unused: experts, zero: dense}
    names = [("router", router), ("expert", expert), ("unused", unused), ("zero", zero)]
    scheduler = MoeZero2GradSync(working, mapping, names, [dense, experts, dense])
    assert [event for event in collectives.events if event[0] == "metadata"] == [
        ("metadata", dense),
        ("metadata", experts),
    ]
    zero.grad = torch.zeros_like(zero)  # Explicit zero is active, unlike None.
    collectives.reductions.extend([(dense, None), (dense, [1, 0]), (experts, [1, 0])])
    events, pending = [], []
    scheduler.reduce(*_callbacks(events, pending))
    additions = [event for event in events if event[0] == "add"]
    assert [(id(event[1]), event[2]) for event in additions] == [(id(router), 0), (id(zero), 1), (id(expert), 0)]
    assert all(torch.count_nonzero(event[3]) == 0 for event in additions)
    assert unused.grad is None
    assert [event[0] for event in events] == ["empty", "add", "add", "flush", "empty", "add", "flush", "empty"]
    assert not collectives.reductions


def test_alias_frozen_empty_and_identical_group(collectives):
    group, empty = _Group(), _Group()
    parameter, frozen = _parameter(), _parameter(requires_grad=False)
    scheduler = MoeZero2GradSync(
        {0: [parameter, frozen]},
        {parameter: group, frozen: group},
        [("first", parameter), ("alias", parameter), ("frozen", frozen)],
        [group, group, empty],
    )
    parameter.grad = torch.ones_like(parameter)
    collectives.events.clear()
    events, pending = [], []
    scheduler.reduce(*_callbacks(events, pending))
    assert sum(event[0] == "add" for event in events) == 1
    assert all(event[1] is group for event in collectives.events if event[0] == "max")
    assert frozen.grad is None


def test_completely_empty_optimizer_schedule(collectives):
    group = _Group()
    scheduler = MoeZero2GradSync({0: []}, {}, [], [group])
    events, pending = [], []
    scheduler.reduce(*_callbacks(events, pending))
    assert not any(event[0] == "add" for event in events)


def test_metadata_uses_names_and_shapes_instead_of_rank_local_parameter_ids(collectives):
    group = _Group()
    for _ in range(2):
        parameter = _parameter()
        MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    torch.testing.assert_close(collectives.packets[0], collectives.packets[1], rtol=0, atol=0)


def test_empty_optimizer_groups_change_metadata_packet(collectives):
    group, parameter = _Group(), _parameter()
    for working in ({0: [parameter], 1: []}, {0: [parameter]}):
        MoeZero2GradSync(working, {parameter: group}, [("p", parameter)], [group])
    assert not torch.equal(collectives.packets[0], collectives.packets[1])


def test_peer_with_extra_empty_optimizer_group_is_rejected(collectives):
    group, parameter = _Group(), _parameter()
    MoeZero2GradSync({0: [parameter], 1: []}, {parameter: group}, [("p", parameter)], [group])
    collectives.peer_packets[group] = collectives.packets[-1]
    with pytest.raises(RuntimeError, match="schedule"):
        MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])


def test_expert_metadata_error_is_propagated_after_all_group_handshakes(collectives):
    dense, experts, parameter = _Group(), _Group(), _parameter()
    collectives.bad_metadata[experts] = 7
    with pytest.raises(RuntimeError, match="schedule"):
        MoeZero2GradSync({0: [parameter]}, {parameter: experts}, [("p", parameter)], [dense, experts])
    assert collectives.events == [("metadata", dense), ("metadata", experts), ("max", dense, 1)]


@pytest.mark.parametrize("bad_index", [0, 7])
def test_metadata_mismatch_fails_before_gradient_schedule(collectives, bad_index):
    group = _Group()
    parameter = _parameter()
    collectives.bad_metadata[group] = bad_index
    with pytest.raises(RuntimeError, match="schedule"):
        MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    assert all(event[0] != "max" or event[2] == 1 for event in collectives.events)


@pytest.mark.parametrize("mutation", ["membership", "order", "requires_grad", "shape", "dtype", "mapping"])
def test_dynamic_schedule_change_is_coordinated_before_presence(collectives, mutation):
    group = _Group()
    first, second = _parameter(), _parameter()
    working, mapping = {0: [first, second]}, {first: group, second: group}
    scheduler = MoeZero2GradSync(working, mapping, [("first", first), ("second", second)], [group])
    if mutation == "membership":
        working[0].append(_parameter())
    elif mutation == "order":
        working[0].reverse()
    elif mutation == "requires_grad":
        first.requires_grad_(False)
    elif mutation == "shape":
        first.data = torch.ones(2)
    elif mutation == "dtype":
        first.data = first.data.double()
    else:
        mapping[first] = _Group()
    events, pending = [], []
    collectives.events.clear()
    with pytest.raises(RuntimeError, match="schedule"):
        scheduler.reduce(*_callbacks(events, pending))
    assert events == []
    assert collectives.events == [("max", group, 1)]


def test_remote_invalid_rank_fails_before_presence(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    collectives.reductions.append((group, [1]))
    with pytest.raises(RuntimeError, match="schedule"):
        scheduler.reduce(lambda *args: pytest.fail("no gradient may be queued"), lambda: None, lambda: None)


def test_original_frozen_optimizer_parameter_cannot_be_unfrozen(collectives):
    group, parameter, frozen = _Group(), _parameter(), _parameter(requires_grad=False)
    scheduler = MoeZero2GradSync(
        {0: [parameter]},
        {parameter: group},
        [("p", parameter), ("frozen", frozen)],
        [group],
        tracked_parameters=(parameter, frozen),
    )
    frozen.requires_grad_(True)
    with pytest.raises(RuntimeError, match="schedule.*requires_grad"):
        scheduler.reduce(lambda *args: pytest.fail("no gradient may be queued"), lambda: None, lambda: None)


def test_owner_invalid_reason_uses_coordinated_failure(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    with pytest.raises(RuntimeError, match="schedule.*master group changed"):
        scheduler.reduce(
            lambda *args: pytest.fail("no gradient may be queued"),
            lambda: None,
            lambda: None,
            invalid_reason="master group changed",
        )


def test_validate_checks_state_without_sending_presence(collectives):
    group, first, second = _Group(), _parameter(), _parameter()
    scheduler = MoeZero2GradSync(
        {0: [first, second]}, {first: group, second: group}, [("first", first), ("second", second)], [group]
    )
    first.grad = torch.ones_like(first)
    collectives.events.clear()
    scheduler.validate()
    assert collectives.events == [("max", group, 1)]
    assert first.grad is not None


def test_validate_owner_failure_is_coordinated_without_presence(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    collectives.events.clear()
    with pytest.raises(RuntimeError, match="schedule.*unreduced gradients"):
        scheduler.validate(invalid_reason="unreduced gradients")
    assert collectives.events == [("max", group, 1)]


def test_malformed_working_group_is_coordinated_before_presence(collectives):
    group, parameter = _Group(), _parameter()
    working = {0: [parameter]}
    scheduler = MoeZero2GradSync(working, {parameter: group}, [("p", parameter)], [group])
    working[0] = None
    with pytest.raises(RuntimeError, match="schedule"):
        scheduler.reduce(lambda *args: pytest.fail("no gradient may be queued"), lambda: None, lambda: None)


def test_sparse_gradient_is_rejected_before_gradient_communication(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    parameter.grad = torch.sparse_coo_tensor([[0]], [1.0], size=(1,), check_invariants=True)
    with pytest.raises(RuntimeError, match="schedule.*sparse"):
        scheduler.reduce(lambda *args: pytest.fail("no gradient may be queued"), lambda: None, lambda: None)


@pytest.mark.parametrize("invalid", ["duplicate", "unnamed", "missing_group"])
def test_invalid_initial_membership_is_coordinated(collectives, invalid):
    group, parameter = _Group(), _parameter()
    working = {0: [parameter, parameter] if invalid == "duplicate" else [parameter]}
    names = [] if invalid == "unnamed" else [("p", parameter)]
    mapping = {parameter: _Group() if invalid == "missing_group" else group}
    with pytest.raises(RuntimeError, match="schedule"):
        MoeZero2GradSync(working, mapping, names, [group])
    assert any(event[0] == "metadata" for event in collectives.events)


def test_adamw_none_zero_and_reactivation_match_independent_oracle(collectives):
    group = _Group()
    actual, expected, never_used = _parameter(2.0), _parameter(2.0), _parameter(3.0)
    optimizer = torch.optim.AdamW([actual, never_used], lr=0.03, weight_decay=0.2)
    oracle = torch.optim.AdamW([expected], lr=0.03, weight_decay=0.2)
    scheduler = MoeZero2GradSync(
        {0: [actual, never_used]}, {actual: group, never_used: group}, [("p", actual), ("unused", never_used)], [group]
    )
    # First creates momentum; second is globally unused; third is explicitly zero;
    # fourth has only a remote gradient. Routing counts cannot substitute for this mask.
    for local, remote in [(2.0, 4.0), (None, None), (0.0, None), (None, -1.0)]:
        actual.grad = None if local is None else torch.tensor([local])
        collectives.reductions.extend([(group, None), (group, [int(remote is not None), 0])])
        reduced = []

        def add(parameter, group_id):
            assert parameter is actual
            reduced.append((parameter.grad.clone() + (0 if remote is None else remote)) / 2)

        scheduler.reduce(add, lambda: None, lambda: None)
        actual.grad = reduced[0] if reduced else None
        expected.grad = (
            None if local is None and remote is None else torch.tensor([(float(local or 0) + float(remote or 0)) / 2])
        )
        optimizer.step()
        oracle.step()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if expected in oracle.state:
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(optimizer.state[actual][key], oracle.state[expected][key], rtol=0, atol=0)
        assert never_used not in optimizer.state
        torch.testing.assert_close(never_used, torch.tensor([3.0]), rtol=0, atol=0)


def test_last_unused_microbatch_does_not_erase_prior_accumulation(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    accumulated = torch.zeros_like(parameter)

    def add(parameter, group_id):
        accumulated.add_(parameter.grad)
        parameter.grad = None

    parameter.grad = torch.tensor([2.0])
    scheduler.reduce(add, lambda: None, lambda: None)
    assert parameter.grad is None
    scheduler.reduce(add, lambda: None, lambda: None)
    torch.testing.assert_close(accumulated, torch.tensor([2.0]), rtol=0, atol=0)


def test_pending_bucket_prevents_group_switch(collectives):
    group, parameter = _Group(), _parameter()
    scheduler = MoeZero2GradSync({0: [parameter]}, {parameter: group}, [("p", parameter)], [group])
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(RuntimeError, match="schedule.*pending"):
        scheduler.reduce(lambda *args: None, lambda: None, lambda: (_ for _ in ()).throw(AssertionError("pending")))
