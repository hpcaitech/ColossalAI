"""CPU coverage for the experimental flat ZeRO-2 partition and reductions."""

from collections import deque
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from colossalai.utils.distributed import destroy_worker_process_group
from examples.worldmodel.cloudrobo_wm.flat_param12 import (
    FlatPartitionPlan,
    assign_balanced_rank_owners,
    build_ds_contiguous_partition_plan,
    clip_grads_ds_style,
    compute_ds_style_grad_norm,
    plan_ds_ipg_subbuckets,
    pop_flat_elements,
)


def test_balanced_plan_is_deterministic_and_preserves_order():
    params = [torch.empty(n) for n in (17, 1, 9, 3, 2)]
    plan = assign_balanced_rank_owners(params, world_size=3, lpt_tail_fraction=1, alignment=8)
    again = assign_balanced_rank_owners(iter(params), world_size=3, lpt_tail_fraction=1, alignment=8)
    assert isinstance(plan, FlatPartitionPlan)
    assert plan.owner_by_pid == again.owner_by_pid
    assert [plan.owner_by_pid[id(p)] for p in params] == [0, 2, 1, 2, 2]
    assert plan.rank_valid_lengths == [17, 9, 6]
    assert plan.partition_size == 24  # each rank has room, including the skewed rank
    assert sum(len(rank) for rank in plan.rank_params) == len(params)
    for rank, owned in enumerate(plan.rank_params):
        assert [id(p) for p in owned] == [id(p) for p in params if plan.owner_by_pid[id(p)] == rank]
        offset = 0
        for p in owned:
            assert plan.rank_spans[rank][id(p)] == (offset, offset + p.numel())
            offset += p.numel()
        assert offset == plan.rank_valid_lengths[rank]
        assert offset <= plan.partition_size


def test_plan_rejects_duplicate_parameters():
    p = torch.empty(3)
    with pytest.raises(ValueError):
        assign_balanced_rank_owners([p, p], 2)


@pytest.mark.parametrize(
    "sizes,world_size,alignment,expected_lengths,expected_partition",
    [
        ((), 3, 8, [0, 0, 0], 0),
        ((0, 0), 2, 8, [0, 0], 0),
        ((7,), 2, 8, [7, 0], 8),
        ((8, 8), 2, 8, [8, 8], 8),
        ((9, 8), 2, 8, [9, 8], 16),
    ],
)
def test_partition_boundaries(sizes, world_size, alignment, expected_lengths, expected_partition):
    params = [torch.empty(size) for size in sizes]
    plan = assign_balanced_rank_owners(params, world_size, lpt_tail_fraction=0, alignment=alignment)
    assert plan.rank_valid_lengths == expected_lengths
    assert plan.partition_size == expected_partition
    assert len(plan.rank_params) == world_size
    for rank, owned in enumerate(plan.rank_params):
        offset = 0
        for param in owned:
            assert plan.rank_spans[rank][id(param)] == (offset, offset + param.numel())
            offset += param.numel()
        assert offset == expected_lengths[rank]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 0},
        {"world_size": True},
        {"alignment": 0},
        {"alignment": True},
        {"lpt_tail_fraction": -0.01},
        {"lpt_tail_fraction": 1.01},
        {"lpt_tail_fraction": float("nan")},
    ],
)
def test_partition_rejects_invalid_configuration(kwargs):
    options = {"world_size": 2}
    options.update(kwargs)
    with pytest.raises(ValueError):
        assign_balanced_rank_owners([torch.empty(1)], **options)


def test_pop_flat_elements_whole_cross_boundary_and_insufficient():
    tensors = deque([torch.arange(3), torch.arange(3, 7).reshape(2, 2), torch.arange(7, 9)])
    assert pop_flat_elements(tensors, 0) == []
    assert torch.equal(torch.cat(pop_flat_elements(tensors, 3)), torch.arange(3))
    assert torch.equal(torch.cat(pop_flat_elements(tensors, 5)), torch.arange(3, 8))
    assert len(tensors) == 1 and torch.equal(tensors[0], torch.tensor([8]))
    before = list(tensors)
    with pytest.raises(ValueError):
        pop_flat_elements(tensors, 2)
    assert len(tensors) == len(before) and all(a is b for a, b in zip(tensors, before))
    assert torch.equal(torch.cat(pop_flat_elements(tensors, 1)), torch.tensor([8]))
    assert not tensors


@pytest.mark.parametrize("chunk_size", [1, 3, 4, 5, 9])
def test_bucket_chunks_preserve_elements_across_tensor_boundaries(chunk_size):
    tensors = deque([torch.arange(3), torch.empty(0, dtype=torch.long), torch.arange(3, 7), torch.arange(7, 9)])
    chunks = []
    remaining = 9
    while remaining:
        count = min(chunk_size, remaining)
        chunks.extend(pop_flat_elements(tensors, count))
        remaining -= count
    assert torch.equal(torch.cat(chunks), torch.arange(9))
    assert not tensors


@pytest.mark.parametrize("count", [-1, True, 1.5])
def test_bucket_rejects_invalid_counts_without_mutation(count):
    tensor = torch.arange(3)
    tensors = deque([tensor])
    with pytest.raises(ValueError):
        pop_flat_elements(tensors, count)
    assert len(tensors) == 1 and tensors[0] is tensor


@pytest.mark.parametrize("values", [[float("inf")], [float("nan")], [1e30], [1e-30], [0.0]])
def test_grad_norm_invalid_overflow_underflow_returns_none(values):
    assert compute_ds_style_grad_norm([torch.tensor(values)], [], "cpu") == (None, None)


def test_grad_norm_and_clip_foreach_fallback():
    grads = [torch.tensor([3.0]), torch.tensor([4.0])]
    with patch.object(torch, "_foreach_norm", side_effect=RuntimeError("not supported")):
        value, tensor = compute_ds_style_grad_norm(grads, [], "cpu")
    assert value == pytest.approx(5.0)
    torch.testing.assert_close(tensor, torch.tensor([5.0]))
    with patch.object(torch, "_foreach_mul_", side_effect=RuntimeError("not supported")):
        clip_grads_ds_style(grads, tensor, clip_norm=1.0, div_scale=2.0)
    expected_scale = 1 / (2 * ((5 / 2 + 1e-6) / 1.0))
    torch.testing.assert_close(grads[0], torch.tensor([3 * expected_scale]))
    torch.testing.assert_close(grads[1], torch.tensor([4 * expected_scale]))


def _empty_rank_norm_worker(rank, store):
    torch.set_num_threads(1)
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _empty_rank_norm_worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _empty_rank_norm_worker_body(rank):
    gradients = [torch.tensor([3.0, 4.0])] if rank == 0 else []
    value, tensor = compute_ds_style_grad_norm(gradients, [dist.group.WORLD], "cpu")
    assert value == pytest.approx(5.0)
    torch.testing.assert_close(tensor, torch.tensor([5.0]))
    # Both ranks enter the collective even when neither owns a gradient.
    assert compute_ds_style_grad_norm([], [dist.group.WORLD], "cpu") == (None, None)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_grad_norm_reduces_when_a_rank_has_no_gradients(tmp_path):
    mp.spawn(_empty_rank_norm_worker, args=((tmp_path / "norm_store").as_uri(),), nprocs=2)


def _flat_optimizer_worker(rank, store, clip):
    from colossalai.accelerator import set_accelerator

    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _flat_optimizer_worker_body(rank, clip)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _flat_optimizer_worker_body(rank, clip):
    from contextlib import nullcontext

    from torch import nn

    from colossalai.accelerator import get_accelerator
    from colossalai.zero.low_level import GradientOrderConfig, LowLevelZeroOptimizer
    from examples.worldmodel.cloudrobo_wm.flat_zero12 import CloudRoboLowLevelZeroOptimizer

    accelerator = get_accelerator()
    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):
        sizes = (5, 7, 9, 3, 11)  # odd sizes exercise padding on two ranks
        initial = [torch.linspace(-0.8, 0.9, n, dtype=torch.bfloat16) for n in sizes]
        calls = [0, 0]

        def make_zero(flat, index):
            params = [nn.Parameter(p.clone()) for p in initial]

            def pre_boost_hook(grad):
                calls[index] += 1
                return grad * 1.25

            # Hooks installed before construction must still transform gradients.
            for p in params:
                p.register_hook(pre_boost_hook)
            kwargs = {"flat_param": flat, "ds_grad_clip": clip} if flat or clip else {}
            optimizer_cls = CloudRoboLowLevelZeroOptimizer if flat or clip else LowLevelZeroOptimizer
            zero = optimizer_cls(
                torch.optim.AdamW(params, lr=0.01, weight_decay=0.05),
                partition_grad=True,
                master_weights=True,
                gradient_order=GradientOrderConfig(
                    mode="explicit", parameters=tuple(params), fp32_reduce=True, round_reduced_to_grad_dtype=True
                ),
                communication_dtype=torch.float32,
                reduce_bucket_size=8,
                clip_grad_norm=1.0 if clip else 0.0,
                **kwargs,
            )
            return params, zero

        standard_params, standard = make_zero(False, 0)
        flat_params, flat = make_zero(True, 1)
        masters = [nn.Parameter(p.float()) for p in initial]
        reference = torch.optim.AdamW(masters, lr=0.01, weight_decay=0.05)

        def coefficient(n, param_index, step, micro, source_rank):
            return (
                torch.arange(n, dtype=torch.float32) * 0.03125
                + 0.5
                + param_index * 0.125
                + step * 0.0625
                + micro * 0.125
                + source_rank / 128
            )

        for step in range(3):
            # Each backward synchronizes and adds its rounded shard; average two
            # microbatches before applying one AdamW update.
            for micro in range(2):
                for params, zero in ((standard_params, standard), (flat_params, flat)):
                    loss = (
                        sum(
                            (p.float() * coefficient(p.numel(), i, step, micro, rank)).sum()
                            for i, p in enumerate(params)
                        )
                        / 2
                    )
                    zero.backward(loss)
            for i, master in enumerate(masters):
                grads = []
                for micro in range(2):
                    rank_grads = [
                        ((coefficient(master.numel(), i, step, micro, r) / 2).to(torch.bfloat16) * 1.25).float()
                        for r in range(2)
                    ]
                    grads.append(((rank_grads[0] + rank_grads[1]) / 2).to(torch.bfloat16).float())
                master.grad = grads[0] + grads[1]
            if clip:
                norm = torch.sqrt(sum(g.grad.square().sum() for g in masters))
                scale = max((norm.item() + 1e-6) / 1.0, 1.0)
                for master in masters:
                    master.grad.div_(scale)
            reference.step()
            reference.zero_grad()
            standard.step()
            flat.step()
            for actual, other, master in zip(flat_params, standard_params, masters):
                torch.testing.assert_close(actual, other, rtol=0, atol=0)
                torch.testing.assert_close(actual, master.to(torch.bfloat16), rtol=0, atol=0)
            standard.zero_grad()
            flat.zero_grad()
        assert calls == [len(sizes) * 2 * 3] * 2


@pytest.mark.parametrize("clip", [False, True])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_flat_zero2_matches_standard_and_adamw_reference(tmp_path, clip):
    mp.spawn(_flat_optimizer_worker, args=((tmp_path / "optimizer_store").as_uri(), clip), nprocs=2)


def test_ds_norm_respects_nonunit_weights():
    value, tensor = compute_ds_style_grad_norm(
        [torch.tensor([3.0]), torch.tensor([4.0])], [], "cpu", weights=[4.0, 0.25]
    )
    assert value == pytest.approx(40**0.5)
    torch.testing.assert_close(tensor, torch.tensor([40**0.5]))


def _edge_cases_worker(rank, store):
    from colossalai.accelerator import set_accelerator

    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _edge_cases_worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _edge_cases_worker_body(rank):
    from contextlib import nullcontext

    from torch import nn

    from colossalai.accelerator import get_accelerator
    from colossalai.zero.low_level import GradientOrderConfig, LowLevelZeroOptimizer
    from examples.worldmodel.cloudrobo_wm.flat_zero12 import CloudRoboLowLevelZeroOptimizer

    accelerator = get_accelerator()
    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):

        def make(flat, size=5):
            model = nn.Linear(size, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1.0)
            p = model.weight
            zero = CloudRoboLowLevelZeroOptimizer(
                torch.optim.SGD(model.parameters(), lr=0.1),
                partition_grad=True,
                flat_param=flat,
                ds_grad_clip=True,
                clip_grad_norm=1.0,
                gradient_order=GradientOrderConfig(
                    mode="explicit",
                    parameters=(p,),
                    fp32_reduce=True,
                    round_reduced_to_grad_dtype=True,
                    raise_on_nonfinite=True,
                ),
                communication_dtype=torch.float32,
                reduce_bucket_size=8,
            )
            return model, zero

        # FP32's direct norm overflows/underflows here; the optimizer must
        # fall back to a scaled norm and use it for clipping on both paths.
        for flat in (False, True):
            for magnitude in (1e25, 1e-30):
                model, zero = make(flat)
                zero.backward(model.weight.sum() * magnitude)
                zero.step()
                assert zero.get_grad_norm() == pytest.approx(5**0.5 * magnitude, rel=2e-5)
                assert torch.isfinite(model.weight).all()
                zero.zero_grad()
            model, zero = make(flat)
            before = model.weight.detach().clone()
            zero.backward(model.weight.sum() * float("nan"))
            with pytest.raises(FloatingPointError):
                zero.step()
            torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
            # A subsequent finite backward must not retain the failed gradient.
            zero.backward(model.weight.sum())
            zero.step()
            assert torch.isfinite(model.weight).all()
            assert zero.get_grad_norm() == pytest.approx(5**0.5, rel=2e-5)
            zero.zero_grad()

        # A single flat-owned parameter leaves one rank empty; both ranks
        # must participate in collectives over multiple updates.
        model, zero = make(True)
        for _ in range(2):
            zero.backward(model.weight.sum())
            zero.step()
            zero.zero_grad()
        torch.testing.assert_close(
            model.weight, torch.full_like(model.weight, 1.0 - 0.2 / (5**0.5 + 1e-6)), rtol=0, atol=2e-6
        )
        with pytest.raises(NotImplementedError):
            zero.state_dict()
        with pytest.raises(NotImplementedError):
            zero.load_state_dict({})
        with pytest.raises(NotImplementedError):
            list(zero.state_dict_shard())

        # Replacing model storage must be reflected in the flat masters.
        with torch.no_grad():
            model.weight.data = torch.full_like(model.weight, 2.0)
        zero.update_master_params(model)
        zero.backward(model.weight.sum())
        zero.step()
        torch.testing.assert_close(
            model.weight, torch.full_like(model.weight, 2.0 - 0.1 / (5**0.5 + 1e-6)), rtol=0, atol=2e-6
        )
        zero.zero_grad()

        # Invalid modes must fail before training starts.
        for invalid in (
            {"partition_grad": False},
            {"master_weights": False},
            {"cpu_offload": True},
            {"fp8_communication": True},
            {"overlap_communication": True},
            {"overlap_allgather": True},
            {"reuse_fp32_grad": True},
            {"reduce_bucket_size": 0},
        ):
            p = nn.Parameter(torch.ones(5))
            options = dict(
                partition_grad=True,
                master_weights=True,
                flat_param=True,
                gradient_order=GradientOrderConfig(mode="explicit", parameters=(p,)),
            )
            options.update(invalid)
            with pytest.raises(ValueError):
                CloudRoboLowLevelZeroOptimizer(torch.optim.SGD([p], lr=0.1), **options)
        p = nn.Parameter(torch.ones(5))
        with pytest.raises(ValueError):
            CloudRoboLowLevelZeroOptimizer(torch.optim.SGD([p], lr=0.1), partition_grad=True, flat_param=True)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_flat_zero2_norm_errors_empty_rank_and_unsupported_modes(tmp_path):
    mp.spawn(_edge_cases_worker, args=((tmp_path / "edge_store").as_uri(),), nprocs=2)


def _flat_ds_exact_reference_worker(rank, store, bucket_size, clip):
    from colossalai.accelerator import set_accelerator

    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _flat_ds_exact_reference_worker_body(rank, bucket_size, clip)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _flat_ds_exact_reference_worker_body(rank, bucket_size, clip):
    from contextlib import nullcontext

    from torch import nn

    from colossalai.accelerator import get_accelerator
    from colossalai.zero.low_level import GradientOrderConfig, LowLevelZeroOptimizer
    from examples.worldmodel.cloudrobo_wm.flat_zero12 import CloudRoboLowLevelZeroOptimizer

    accelerator = get_accelerator()
    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):
        # Fourteen elements pad to sixteen; the eight-element partition splits the second tensor.
        sizes = (3, 7, 4)
        initial = [torch.linspace(-0.7, 0.8, n, dtype=torch.bfloat16) for n in sizes]
        model = nn.ParameterList([nn.Parameter(x.clone()) for x in initial])
        zero = CloudRoboLowLevelZeroOptimizer(
            torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05),
            partition_grad=True,
            master_weights=True,
            flat_param=True,
            flat_ds_exact=True,
            gradient_order=GradientOrderConfig(
                mode="explicit",
                parameters=tuple(model),
                fp32_reduce=True,
                round_reduced_to_grad_dtype=True,
                raise_on_nonfinite=True,
            ),
            communication_dtype=torch.float32,
            reduce_bucket_size=bucket_size,
            clip_grad_norm=1.0 if clip else 0.0,
        )
        masters = [nn.Parameter(x.float()) for x in initial]
        reference = torch.optim.AdamW(masters, lr=0.01, weight_decay=0.05)

        def coefficient(n, i, step, micro, source_rank):
            return (
                torch.arange(n, dtype=torch.float32) * 0.0391
                + 0.31
                + i * 0.13
                + step * 0.07
                + micro * 0.11
                + source_rank * 0.083
            )

        # Compare raw FP32 bits to a separately reduced BF16 negative zero.
        reference_zero = torch.tensor([-0.0], dtype=torch.bfloat16).div_(2).float()
        dist.all_reduce(reference_zero)
        reference_zero = reference_zero.to(torch.bfloat16).float().view(torch.int32).item()
        zero.backward(sum(p.float().sum() * -0.0 for p in model))
        for p in model:
            actual_bits = zero.get_param_grad(p).contiguous().view(torch.int32)
            assert torch.all(actual_bits == reference_zero)
        zero.zero_grad()

        for step in range(3):
            for p in model:
                assert zero.get_param_grad(p) is None
            expected_grads = [torch.zeros_like(master) for master in masters]
            for micro in range(2):
                loss = (
                    sum((p.float() * coefficient(p.numel(), i, step, micro, rank)).sum() for i, p in enumerate(model))
                    / 2
                )
                zero.backward(loss)
                for i, master in enumerate(masters):
                    # Autograd casts to BF16, then DeepSpeed divides each rank's
                    # gradient in BF16 before FP32 reduction and BF16 rounding.
                    scaled = [
                        ((coefficient(master.numel(), i, step, micro, source) / 2).to(torch.bfloat16) / 2).float()
                        for source in range(2)
                    ]
                    reduced = (scaled[0] + scaled[1]).to(torch.bfloat16)
                    # The training adapter accumulates each rounded reduced
                    # microbatch in FP32, outside DeepSpeed's optimizer.
                    expected_grads[i] += reduced.float()
                    actual = zero.get_param_grad(model[i])  # collective on both ranks
                    assert actual.dtype == torch.float32 and actual.shape == model[i].shape
                    torch.testing.assert_close(actual, expected_grads[i], rtol=0, atol=0)
            norm = torch.sqrt(sum(grad.double().square().sum() for grad in expected_grads)).float()
            scale = max((norm.item() + 1e-6) / 1.0, 1.0) if clip else 1.0
            for master, expected in zip(masters, expected_grads):
                master.grad = expected / scale
            reference.step()
            reference.zero_grad()
            zero.step()
            assert zero.get_grad_norm() == pytest.approx(norm.item(), rel=1e-6)
            for actual, master in zip(model, masters):
                torch.testing.assert_close(actual, master.to(torch.bfloat16), rtol=0, atol=0)
            zero.zero_grad()

        # The full working values must be copied back to FP32 master shards,
        # including the parameter that crosses the partition boundary.
        with torch.no_grad():
            for i, p in enumerate(model):
                p.data = torch.full_like(p, 1.5 + i)
        zero.update_master_params(model)
        for i, p in enumerate(model):
            torch.testing.assert_close(p, torch.full_like(p, 1.5 + i), rtol=0, atol=0)
        # A zero gradient still causes AdamW weight decay; its reference
        # preserves optimizer moments from the three preceding updates.
        for i, master in enumerate(masters):
            with torch.no_grad():
                master.fill_(1.5 + i)
            master.grad = torch.zeros_like(master)
        zero.backward(sum(p.float().sum() * 0 for p in model))
        reference.step()
        zero.step()
        for actual, master in zip(model, masters):
            torch.testing.assert_close(actual, master.to(torch.bfloat16), rtol=0, atol=0)
        zero.zero_grad()

        before = [p.detach().clone() for p in model]
        zero.backward(sum(p.float().sum() for p in model) * float("nan"))
        with pytest.raises(FloatingPointError):
            zero.step()
        for p, previous in zip(model, before):
            torch.testing.assert_close(p, previous, rtol=0, atol=0)
        # BF16 gradients remain finite but their FP32 squared norm overflows.
        zero.backward(sum(p.float().sum() for p in model) * 1e30)
        with pytest.raises(FloatingPointError):
            zero.step()
        for p, previous in zip(model, before):
            torch.testing.assert_close(p, previous, rtol=0, atol=0)
        for operation in (zero.state_dict, lambda: zero.load_state_dict({}), lambda: list(zero.state_dict_shard())):
            with pytest.raises(NotImplementedError):
                operation()

        for invalid in (
            {"flat_param": False},
            {"partition_grad": False},
            {"master_weights": False},
            {"cpu_offload": True},
            {"overlap_communication": True},
            {"reuse_fp32_grad": True},
            {"communication_dtype": torch.bfloat16},
            {"reduce_bucket_size": 0},
        ):
            param = nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
            options = dict(
                flat_param=True,
                flat_ds_exact=True,
                partition_grad=True,
                master_weights=True,
                communication_dtype=torch.float32,
                gradient_order=GradientOrderConfig(
                    mode="explicit", parameters=(param,), fp32_reduce=True, round_reduced_to_grad_dtype=True
                ),
            )
            options.update(invalid)
            with pytest.raises(ValueError):
                CloudRoboLowLevelZeroOptimizer(torch.optim.SGD([param], lr=0.1), **options)
        for fp32_reduce, round_reduced in ((False, True), (True, False)):
            param = nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
            with pytest.raises(ValueError):
                CloudRoboLowLevelZeroOptimizer(
                    torch.optim.SGD([param], lr=0.1),
                    flat_param=True,
                    flat_ds_exact=True,
                    partition_grad=True,
                    gradient_order=GradientOrderConfig(
                        mode="explicit",
                        parameters=(param,),
                        fp32_reduce=fp32_reduce,
                        round_reduced_to_grad_dtype=round_reduced,
                    ),
                )
        param = nn.Parameter(torch.ones(3, dtype=torch.float32))
        with pytest.raises(ValueError):
            CloudRoboLowLevelZeroOptimizer(
                torch.optim.SGD([param], lr=0.1),
                flat_param=True,
                flat_ds_exact=True,
                partition_grad=True,
                gradient_order=GradientOrderConfig(
                    mode="explicit", parameters=(param,), fp32_reduce=True, round_reduced_to_grad_dtype=True
                ),
            )

        # One rank skips a parameter in the second synchronized microbatch.
        # The zero policy keeps the first microbatch's accumulated gradient;
        # the error policy must report the missing gradient on both ranks.
        for policy in ("zero", "error"):
            a = nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
            b = nn.Parameter(torch.ones(7, dtype=torch.bfloat16))
            candidate = CloudRoboLowLevelZeroOptimizer(
                torch.optim.SGD([a, b], lr=0.1),
                flat_param=True,
                flat_ds_exact=True,
                partition_grad=True,
                gradient_order=GradientOrderConfig(
                    mode="explicit",
                    parameters=(a, b),
                    missing_grad_policy=policy,
                    fp32_reduce=True,
                    round_reduced_to_grad_dtype=True,
                ),
            )
            candidate.backward(a.float().sum() + b.float().sum())
            loss = a.float().sum() + (b.float().sum() * 4 if rank == 0 else 0)
            if policy == "error":
                with pytest.raises(RuntimeError, match="did not participate"):
                    candidate.backward(loss)
            else:
                candidate.backward(loss)
                torch.testing.assert_close(candidate.get_param_grad(b), torch.full((7,), 3.0), rtol=0, atol=0)


@pytest.mark.parametrize("bucket_size,clip", [(4, False), (128, True)])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_flat_ds_exact_against_independent_reference(tmp_path, bucket_size, clip):
    mp.spawn(_flat_ds_exact_reference_worker, args=((tmp_path / "exact_store").as_uri(), bucket_size, clip), nprocs=2)


def test_ds_contiguous_partition_slices_and_padding():
    params = [torch.empty(n) for n in (3, 7, 4)]
    plan = build_ds_contiguous_partition_plan(iter(params), 2)
    assert (plan.total_numel, plan.padded_numel, plan.partition_size) == (14, 16, 8)
    assert plan.rank_valid_lengths == (8, 6)
    assert [
        (next(i for i, p in enumerate(params) if p is s.param), s.param_offset, s.partition_offset, s.numel)
        for s in plan.rank_slices[0]
    ] == [(0, 0, 0, 3), (1, 0, 3, 5)]
    assert [
        (next(i for i, p in enumerate(params) if p is s.param), s.param_offset, s.partition_offset, s.numel)
        for s in plan.rank_slices[1]
    ] == [(1, 5, 0, 2), (2, 0, 2, 4)]
    small = build_ds_contiguous_partition_plan([torch.empty(1)], 3)
    assert (small.padded_numel, small.partition_size, small.rank_valid_lengths) == (6, 2, (1, 0, 0))


@pytest.mark.parametrize("case", ["empty", "zero", "duplicate", "bad_world"])
def test_ds_contiguous_partition_rejects_invalid_inputs(case):
    param = torch.empty(1)
    params = {"empty": [], "zero": [torch.empty(0)], "duplicate": [param, param], "bad_world": [param]}[case]
    with pytest.raises(ValueError):
        build_ds_contiguous_partition_plan(params, 0 if case == "bad_world" else 2)


def test_ds_ipg_buckets_honor_parameter_boundaries_and_rank_slices():
    params = [torch.empty(n) for n in (3, 7, 4)]
    plan = build_ds_contiguous_partition_plan(params, 2)
    # Reverse gradient-ready order. A 7-element parameter is oversized at a
    # limit of 4 and must remain whole in its own IPG bucket.
    assert plan_ds_ipg_subbuckets(plan, reversed(params), 4) == (
        (((1, 0, 4),),),
        (((0, 0, 5),), ((1, 5, 2),)),
        (((0, 0, 3),),),
    )
    # Exactly filling the IPG limit keeps tensors together; rank 0 ranges are
    # separated by the rank 1 slice and must not be merged.
    assert plan_ds_ipg_subbuckets(plan, reversed(params), 10) == (
        (((1, 0, 4),),),
        (((0, 0, 5), (1, 5, 2), (0, 7, 3)),),
    )
    assert plan_ds_ipg_subbuckets(plan, reversed(params), 10, False) == (
        (((1, 0, 4),),),
        (((0, 0, 5), (0, 7, 3)), ((1, 5, 2),)),
    )
    with pytest.raises(ValueError):
        plan_ds_ipg_subbuckets(plan, params, 0)


def test_specialized_options_are_not_public_optimizer_arguments():
    import inspect

    from colossalai.booster.plugin.hybrid_parallel_plugin import HybridParallelPlugin, HybridParallelZeroOptimizer
    from colossalai.zero.low_level import LowLevelZeroOptimizer

    specialized = {"flat_param", "flat_ds_exact", "ds_grad_clip"}
    for cls in (LowLevelZeroOptimizer, HybridParallelZeroOptimizer):
        assert specialized.isdisjoint(inspect.signature(cls).parameters)
    assert {f"zero_{name}" for name in specialized}.isdisjoint(inspect.signature(HybridParallelPlugin).parameters)
    assert {"gradient_order", "allgather_bucket_size", "reuse_fp32_grad"} <= set(
        inspect.signature(LowLevelZeroOptimizer).parameters
    )
    assert {"zero_gradient_order", "zero_allgather_bucket_size_in_m", "zero_reuse_fp32_grad"} <= set(
        inspect.signature(HybridParallelPlugin).parameters
    )


def test_nonflat_cloudrobo_mixin_delegates_to_base_optimizer():
    from unittest.mock import Mock

    from colossalai.zero.low_level import LowLevelZeroOptimizer
    from examples.worldmodel.cloudrobo_wm import flat_zero12

    zero = flat_zero12.CloudRoboLowLevelZeroOptimizer.__new__(flat_zero12.CloudRoboLowLevelZeroOptimizer)
    zero._flat_param = False
    zero._flat_ds_exact = False
    zero._ds_grad_clip = False
    zero._ds_norm_tensors = []
    zero._master_weights = True
    zero._dtype = torch.bfloat16
    zero._clip_grad_norm = 1.0
    zero.mixed_precision_mixin = None
    grad = torch.ones(2)
    cases = [
        ("_drain_ordered_queue", ("queue",), {}, ("queue",), {}),
        ("zero_grad", (), {"set_to_none": False}, (), {"set_to_none": False}),
        ("step", (), {}, (None,), {}),
        ("_compute_grad_norm", ([grad],), {}, ([grad], 2.0, None), {}),
        ("_unscale_and_clip_grads", ([grad], 1.0), {}, ([grad], 1.0), {}),
        ("state_dict", (), {}, (), {"pinned_state_dicts": None, "only_on_master": False}),
        ("load_state_dict", ({},), {}, ({},), {}),
        (
            "state_dict_shard",
            (),
            {},
            (),
            {"max_shard_size": 1024, "pinned_state_dicts": None, "only_on_master": False},
        ),
        ("update_master_params", ("model",), {}, ("model",), {}),
        ("get_param_grad", (grad,), {}, (grad,), {}),
        ("get_working_grads_by_group_id", (0,), {}, (0,), {}),
        ("get_param_id_for_grad", (grad,), {}, (grad,), {}),
        ("get_working_grad_by_param_id", (42,), {}, (42,), {}),
        ("get_partitioned_gradients_by_param_id", (0, 42), {}, (0, 42), {}),
    ]
    for name, args, kwargs, expected_args, expected_kwargs in cases:
        with patch.object(LowLevelZeroOptimizer, name, return_value="delegated") as base_method:
            expected_result = None if name == "zero_grad" else "delegated"
            assert getattr(zero, name)(*args, **kwargs) == expected_result
            base_method.assert_called_once_with(*expected_args, **expected_kwargs)

    zero._ds_grad_clip = True
    zero._ds_norm_tensors = ["stale"]
    with patch.object(LowLevelZeroOptimizer, "step", side_effect=lambda closure: list(zero._ds_norm_tensors)):
        assert zero.step() == []
    with (
        patch.object(LowLevelZeroOptimizer, "_compute_grad_norm", return_value=3.0) as base_norm,
        patch.object(flat_zero12, "compute_ds_style_grad_norm", return_value=(None, None)) as ds_norm,
    ):
        assert zero._compute_grad_norm([grad], norm_type=float("inf")) == 3.0
        ds_norm.assert_not_called()
        base_norm.assert_called_once_with([grad], float("inf"), None)
        base_norm.reset_mock()
        with (
            patch.object(zero, "_grad_norm_weight", return_value=1.0),
            patch.object(zero, "_grad_norm_process_groups", return_value=[]),
        ):
            assert zero._compute_grad_norm([grad], norm_type="2") == 3.0
        ds_norm.assert_called_once()
        base_norm.assert_called_once_with([grad], 2.0, [1.0])
        assert zero._ds_norm_tensors == [None]
    zero.mixed_precision_mixin = Mock()
    with patch.object(LowLevelZeroOptimizer, "_unscale_and_clip_grads") as base_clip:
        zero._unscale_and_clip_grads([grad], float("inf"))
        base_clip.assert_called_once_with([grad], float("inf"))
        zero.mixed_precision_mixin.get_grad_div_scale.assert_not_called()
