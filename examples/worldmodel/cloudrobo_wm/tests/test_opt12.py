"""Focused regression checks for the bounded CloudRobo 1.2 experiments."""

import pytest
import torch
from torch import nn

from colossalai.multimodal import mot as mot_module
from colossalai.utils.distributed import destroy_worker_process_group
from colossalai.zero.low_level.bookkeeping import tensor_bucket as bucket_module
from examples.worldmodel.cloudrobo_wm.policy import CloudRoboAttentionPolicy
from examples.worldmodel.cloudrobo_wm.train12 import parse_args


@pytest.mark.parametrize("fallback", [False, True])
def test_bucket_gather_destinations_and_fallback(monkeypatch, fallback):
    monkeypatch.setattr(bucket_module.dist, "get_world_size", lambda group: 2)
    shard_a = torch.tensor([1.0, 2.0, 3.0])
    shard_b = torch.tensor([4.0, 5.0])
    shard_c = torch.tensor([6.0, 7.0])
    empty = torch.empty(0)
    contiguous = torch.zeros(6)
    padded = torch.zeros(3)
    backing = torch.zeros(8)
    noncontiguous = backing[::2]
    expected_rows = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]])

    def gather(output, flat, group):
        assert torch.equal(flat, expected_rows[0])
        output.copy_(expected_rows.flatten())

    monkeypatch.setattr(bucket_module, "all_gather_into_flat_tensor_nd", gather)
    if fallback:

        def fail(*args, **kwargs):
            raise RuntimeError("foreach unsupported")

        monkeypatch.setattr(torch, "_foreach_copy_", fail)
    bucket = bucket_module.TensorBucket(100)
    for source, destination in (
        (shard_a, contiguous),
        (shard_b, padded),
        (shard_c, noncontiguous),
        (empty, torch.empty(0)),
    ):
        bucket.add_to_bucket(source, write_back_tensor=destination)
    bucket.all_gather()
    assert torch.equal(contiguous, torch.tensor([1.0, 2.0, 3.0, 11.0, 12.0, 13.0]))
    assert torch.equal(padded, torch.tensor([4.0, 5.0, 14.0]))
    assert torch.equal(noncontiguous, torch.tensor([6.0, 7.0, 16.0, 17.0]))
    assert bucket.is_empty()


def test_checkpoint_mask_selection_and_gradients(monkeypatch):
    schedule = mot_module.LayerCouplingSchedule((mot_module.LayerCouplingMode.JOINT,) * 3)
    streams = [mot_module.MoTStreamSpec("x", nn.Identity())]

    def pre(spec, index, x, payload):
        x = x.unsqueeze(-2)
        return x, x, x, x

    def post(spec, index, out, residual, payload):
        return (out + residual).squeeze(-2)

    class Driver(mot_module.MoTLayerDriver):
        def _run_attention(self, layer_idx, qs, ks, vs, **kwargs):
            return [v * (layer_idx + 1) for v in vs]

    opts = dict(pre_attn_fn=pre, post_attn_fn=post)
    with pytest.raises(ValueError, match="one entry per layer"):
        Driver(streams, schedule, checkpoint_layer_mask=(True,), **opts)
    real_checkpoint = mot_module.checkpoint
    calls = []

    def counted(fn, layer, *args, **kwargs):
        calls.append(layer)
        return real_checkpoint(fn, layer, *args, **kwargs)

    monkeypatch.setattr(mot_module, "checkpoint", counted)
    outputs = []
    for mask, all_layers in (((True, False, True), False), (None, True), (None, False)):
        value = torch.tensor([[[1.0, -2.0], [3.0, 4.0]]], requires_grad=True)
        driver = Driver(streams, schedule, checkpoint_layers=all_layers, checkpoint_layer_mask=mask, **opts)
        start = len(calls)
        out = driver.run({"x": value})["x"]
        out.square().sum().backward()
        if mask is not None:
            assert calls[start:] == [0, 2]
        outputs.append((out.detach(), value.grad.detach()))
    for out, grad in outputs[1:]:
        assert torch.equal(out, outputs[0][0])
        assert torch.equal(grad, outputs[0][1])


def test_bsh_cache_invalidation_on_mask_view_mutation(monkeypatch):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    torch.npu.set_device(0)
    seen = []

    def fake_attention(q, k, v, **kwargs):
        seen.append(kwargs["atten_mask"].clone())
        return (q,)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", fake_attention)
    policy = CloudRoboAttentionPolicy(fast_bsh=True)
    q = torch.zeros(1, 2, 8, device="npu", dtype=torch.bfloat16)
    mask = torch.ones(2, 2, device="npu", dtype=torch.bool)
    policy.bsh_attention(q, q, q, 2, mask)
    policy.bsh_attention(q, q, q, 2, mask)
    assert len(policy._bsh_mask_cache) == 1
    assert torch.equal(seen[0], seen[1])
    mask.view(-1)[0] = False
    policy.bsh_attention(q, q, q, 2, mask)
    assert len(policy._bsh_mask_cache) == 2
    assert not torch.equal(seen[0], seen[2])
    policy.clear_plan_cache()
    assert not policy._bsh_mask_cache


BASE = [
    "--release",
    "/r",
    "--data",
    "/d",
    "--assets",
    "/a",
    "--weights",
    "/w",
    "--output",
    "/o",
    "--smoke-unvalidated",
    "--no-save",
    "--colossal-mot",
    "--steps",
    "1",
    "--accumulation",
    "1",
]


@pytest.mark.parametrize(
    "flags",
    [
        ["--bsh-fast-attention", "--reference-attention"],
        ["--experimental-foreach", "--experimental-npu-fused-adamw"],
        ["--zero-allgather-bucket-m", "0"],
        ["--mot-checkpoint-layers", "-2"],
        ["--npu-fp32-rope", "--resume", "/checkpoint"],
        ["--kernel-parity"],
        ["--kernel-parity", "--npu-fp32-rope", "--steps", "2"],
    ],
)
def test_invalid_experiment_flags(flags):
    with pytest.raises(SystemExit):
        parse_args(BASE + flags)


def test_experiment_safety_and_combined_parity():
    flags = ["--bsh-fast-attention", "--npu-fp32-rope", "--npu-gelu", "--kernel-parity"]
    args = parse_args(BASE + flags)
    assert args.bsh_fast_attention and args.npu_fp32_rope and args.npu_gelu and args.kernel_parity
    for omitted in ("--colossal-mot", "--no-save", "--smoke-unvalidated"):
        with pytest.raises(SystemExit):
            parse_args([arg for arg in BASE if arg != omitted] + flags)


def test_flat_accumulation_schedule_override_guards():
    flags = [
        "--zero-flat-param",
        "--zero-flat-ds-exact",
        "--experimental-ds-rounding",
        "--accumulation",
        "32",
        "--official-metrics",
        "--schedule-total-updates",
        "5542",
        "--schedule-warmup-updates",
        "277",
    ]
    args = parse_args(BASE + flags)
    assert (args.accumulation, args.schedule_total_updates, args.schedule_warmup_updates) == (32, 5542, 277)
    for omitted in ("--smoke-unvalidated", "--no-save"):
        with pytest.raises(SystemExit):
            parse_args([arg for arg in BASE if arg != omitted] + flags)
    for invalid in (
        ["--resume", "/checkpoint"],
        ["--schedule-total-updates", "0"],
        ["--schedule-total-updates", "1", "--steps", "2"],
        ["--schedule-warmup-updates", "-1"],
        ["--schedule-warmup-updates", "5543"],
        ["--accumulation", "433"],
    ):
        with pytest.raises(SystemExit):
            parse_args(BASE + flags + invalid)
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--schedule-warmup-updates", "1"])
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--accumulation", "2", "--official-metrics"])


def _reuse_grad_worker(rank, store):
    from datetime import timedelta

    import torch.distributed as dist

    from colossalai.accelerator import set_accelerator

    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _reuse_grad_worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _reuse_grad_worker_body(rank):
    from contextlib import nullcontext
    from unittest.mock import patch

    from colossalai.accelerator import get_accelerator
    from colossalai.zero.low_level import GradientOrderConfig, LowLevelZeroOptimizer

    accelerator = get_accelerator()
    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):

        def make(reuse, fp32):
            param = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16))
            zero = LowLevelZeroOptimizer(
                torch.optim.SGD([param], lr=0.25),
                partition_grad=True,
                master_weights=True,
                clip_grad_norm=1.0,
                reuse_fp32_grad=reuse,
                gradient_order=GradientOrderConfig(mode="explicit", parameters=(param,), fp32_reduce=fp32),
                reduce_bucket_size=4,
                communication_dtype=torch.float32 if fp32 else torch.bfloat16,
            )
            return param, zero

        reference, ref_zero = make(False, True)
        candidate, opt_zero = make(True, True)
        for step in range(2):
            for param, zero in ((reference, ref_zero), (candidate, opt_zero)):
                zero.backward((param.float() * (rank + step + 2)).sum())
            stored = ref_zero.get_partitioned_gradients_by_param_id(0, id(reference))[0]
            before = stored.clone()
            ref_zero.step()
            opt_zero.step()
            assert torch.equal(stored, before)
            assert ref_zero._master_grad_buffers and not opt_zero._master_grad_buffers
            assert torch.equal(reference, candidate)
            assert ref_zero.get_grad_norm() == opt_zero.get_grad_norm()
            ref_zero.zero_grad()
            opt_zero.zero_grad()

        reference, ref_zero = make(False, False)
        candidate, opt_zero = make(True, False)
        for param, zero in ((reference, ref_zero), (candidate, opt_zero)):
            zero.backward((param.float() * (rank + 2)).sum())
            zero.step()
        assert ref_zero._master_grad_buffers and opt_zero._master_grad_buffers
        assert torch.equal(reference, candidate)
        assert ref_zero.get_grad_norm() == opt_zero.get_grad_norm()


def test_reuse_fp32_grad_is_opt_in_and_falls_back(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_reuse_grad_worker, args=((tmp_path / "reuse-store").as_uri(),), nprocs=2)


def test_reuse_fp32_grad_cli_guard():
    assert parse_args(BASE + ["--zero-reuse-fp32-grad"]).zero_reuse_fp32_grad
    for args in (
        BASE + ["--zero-reuse-fp32-grad", "--resume", "/checkpoint"],
        [arg for arg in BASE if arg != "--no-save"] + ["--zero-reuse-fp32-grad"],
    ):
        with pytest.raises(SystemExit):
            parse_args(args)


def test_flat_ds_exact_cli_guards():
    exact = ["--zero-flat-param", "--zero-flat-ds-exact", "--experimental-ds-rounding"]
    args = parse_args(BASE + exact)
    assert args.zero_flat_param and args.zero_flat_ds_exact and args.experimental_ds_rounding
    invalid = [
        [arg for arg in exact if arg != "--zero-flat-param"],
        [arg for arg in exact if arg != "--experimental-ds-rounding"],
        exact + ["--resume", "/checkpoint"],
        exact + ["--zero-reuse-fp32-grad"],
        exact + ["--zero-overlap-comm"],
        exact + ["--zero-allgather-bucket-m", "1"],
        exact + ["--experimental-foreach"],
        exact + ["--audit-reduced-norm"],
        exact + ["--attention-parity"],
    ]
    for flags in invalid:
        with pytest.raises(SystemExit):
            parse_args(BASE + flags)
    for omitted in ("--no-save", "--smoke-unvalidated"):
        with pytest.raises(SystemExit):
            parse_args([arg for arg in BASE if arg != omitted] + exact)


def test_cloudrobo_plugin_keeps_experiment_flags_local(monkeypatch):
    import inspect
    from functools import wraps

    from colossalai.booster.plugin.hybrid_parallel_plugin import HybridParallelPlugin, HybridParallelZeroOptimizer
    from examples.worldmodel.cloudrobo_wm.flat_zero12 import CloudRoboHybridParallelPlugin

    for cls, names in (
        (HybridParallelPlugin, ("zero_flat_param", "zero_flat_ds_exact", "zero_ds_grad_clip")),
        (HybridParallelZeroOptimizer, ("flat_param", "flat_ds_exact", "ds_grad_clip")),
    ):
        assert not set(names) & set(inspect.signature(cls).parameters)
    for name in ("zero_gradient_order", "zero_allgather_bucket_size_in_m", "zero_reuse_fp32_grad"):
        assert name in inspect.signature(HybridParallelPlugin).parameters

    received = []
    original = HybridParallelPlugin.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        received.append((args, kwargs))

    monkeypatch.setattr(HybridParallelPlugin, "__init__", init)
    plugin = CloudRoboHybridParallelPlugin(
        tp_size=1, pp_size=1, sp_size=1, zero_stage=2, zero_flat_param=True, zero_flat_ds_exact=True
    )
    assert received == [((), {"tp_size": 1, "pp_size": 1, "sp_size": 1, "zero_stage": 2})]
    assert plugin._cloudrobo_zero_options == {"flat_param": True, "flat_ds_exact": True, "ds_grad_clip": False}
    CloudRoboHybridParallelPlugin(tp_size=1, pp_size=1, zero_stage=2, zero_flat_param=True, zero_flat_ds_exact=True)
    with pytest.raises(TypeError):
        CloudRoboHybridParallelPlugin(zero_flat_param=True)
    with pytest.raises(ValueError, match="pure data parallel ZeRO-2"):
        CloudRoboHybridParallelPlugin(
            tp_size=1, pp_size=1, sp_size=1, zero_stage=1, zero_flat_param=True, zero_flat_ds_exact=True
        )
    with pytest.raises(ValueError, match="pure data parallelism"):
        CloudRoboHybridParallelPlugin(tp_size=2, pp_size=1, sp_size=1, zero_flat_param=True)


def test_cloudrobo_plugin_delegation_and_special_optimizer(monkeypatch):
    from colossalai.booster.plugin.hybrid_parallel_plugin import HybridParallelPlugin
    from colossalai.zero.low_level import GradientOrderConfig
    from examples.worldmodel.cloudrobo_wm import flat_zero12

    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    base_calls = []

    class WrappedModel:
        def unwrap(self):
            return model

    wrapped = WrappedModel()

    def configure_base(self, model_arg, optimizer_arg, criterion, dataloader, scheduler):
        base_calls.append(optimizer_arg)
        return wrapped, optimizer_arg, criterion, dataloader, scheduler

    monkeypatch.setattr(HybridParallelPlugin, "configure", configure_base)
    plugin = object.__new__(flat_zero12.CloudRoboHybridParallelPlugin)
    plugin._cloudrobo_zero_options = dict(flat_param=False, flat_ds_exact=False, ds_grad_clip=False)
    plugin.zero_stage = 2
    assert plugin.configure(model, optimizer)[1] is optimizer
    plugin._cloudrobo_zero_options["flat_param"] = True
    assert plugin.configure(model, None)[1] is None
    assert base_calls == [optimizer, None]

    plugin.dp_size = 2
    plugin.precision = "bf16"
    plugin.zero_config = {"reduce_bucket_size": 42}
    plugin.amp_config = {}
    plugin.zero_gradient_order = GradientOrderConfig(mode="explicit", parameters=("bias", "weight"))
    plugin.pp_size = 1
    plugin.shard_group, plugin.replica_group, plugin.tp_group, plugin.pp_group = "dp", None, "tp", "pp"
    plugin.max_norm = 1.0
    seen = {}

    class FakeZeroOptimizer:
        def __init__(self, underlying, wrapped_model, **kwargs):
            self.optim = underlying
            seen.update(kwargs)
            assert wrapped_model is wrapped

        def update_master_params(self):
            pass

        def get_master_to_working_map(self):
            return {"master": "working"}

        def get_param_padding_map(self):
            return {"working": 3}

    monkeypatch.setattr(flat_zero12, "CloudRoboHybridParallelZeroOptimizer", FakeZeroOptimizer)
    result = plugin.configure(model, optimizer)
    assert isinstance(result[1], FakeZeroOptimizer)
    assert base_calls[-1] is None
    assert seen["flat_param"] and not seen["flat_ds_exact"] and not seen["ds_grad_clip"]
    assert seen["gradient_order"].parameters == (model.bias, model.weight)
    assert seen["dp_process_group"] == "dp" and seen["clip_grad_norm"] == 1.0
    assert callable(wrapped.update_master_params)
    assert not set(plugin._cloudrobo_zero_options) & set(plugin.zero_config)

    class FakeDistributedOptim:
        def setup_distributed(self, *args):
            self.setup_args = args

    distributed_optim = FakeDistributedOptim()
    plugin.dp_group = "data"
    monkeypatch.setattr(flat_zero12, "DistributedOptim", FakeDistributedOptim)
    monkeypatch.setattr(flat_zero12, "cast_to_distributed", lambda _: distributed_optim)
    plugin.configure(model, optimizer)
    assert distributed_optim.setup_args == ("tp", "data", {"master": "working"}, {"working": 3}, True)
