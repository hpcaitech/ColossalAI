"""Layer 2, runner: run one ``Setup`` once, in fresh processes (one per device), and record raw data. No metric is
computed here; ``metrics`` turns the record into numbers.

Protocol (the same for every entry, so reports compare):

- Each DP replica builds one batch of fixed shape (seeded by DP rank) and feeds it to every step. TP partners
  share that batch; the entry chooses synthetic or cached text data.
- A step is forward, backward (``booster.backward`` under a plugin), ``optimizer.step`` and ``optimizer.zero_grad``.
  The device is synchronized before the step, after the backward and after the step, so each time covers the device
  work, not only the host launching it. The time after the backward splits the step into forward + backward
  (including the gradient reduction a plugin runs in its backward hooks) and the optimizer (including the parameter
  gathering a sharded optimizer runs in its step).
- Warmup steps are not recorded. Timed steps are recorded on every rank.
- Peak memory is tracked from the first step on, after the model and optimizer are built and boosted.
- Optionally (``Setup.profile_steps``) a few more steps run under the profiler, after the timed ones and outside both
  timing and memory, recording the device timeline (``timeline.py``).

A run that runs out of device memory, or whose process the host kills (out of host memory), is recorded with that
status rather than raised: for a maximum search, "does not fit" is a result. Any other error is raised.

Everything device-specific goes through ``colossalai.accelerator``, so the same code runs on CUDA and Ascend NPU.
"""

import json
import os
import re
import resource
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import ProcessExitedException, ProcessRaisedException

from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.testing import spawn
from tests.kit.numerics.capture.plugins import make_optimizer
from tests.kit.numerics.scenarios._distributed import worker_process_group

from ..config.model import PRETRAINED, BenchmarkSpec, spec_of
from ..config.optimizers import build_optimizer, for_cpu
from ..config.plugins import CONFIGS
from ..config.setup import Setup
from . import timeline
from .counting import count_on_device
from .environment import device_used, environment
from .moe import batch_identity, kernel_calls, moe_path, parallel_coordinates, validate_moe_execution

COMPLETED = "completed"
DEVICE_OUT_OF_MEMORY = "device_out_of_memory"
HOST_OUT_OF_MEMORY = "host_out_of_memory"
# what CUDA (torch.OutOfMemoryError) and Ascend ("NPU out of memory") raise when an allocation fails
_OUT_OF_MEMORY = re.compile(r"OutOfMemoryError|out of memory", re.IGNORECASE)
_FAILURE_PHASE = re.compile(r"Benchmark failure phase: (setup|training|profiling|flops_counting)\b")


@contextmanager
def _failure_phase(phase):
    """Label failures without changing a successful step or hiding the original traceback."""
    try:
        yield
    except Exception as exc:
        # The outer setup context must keep a more specific training/profiling/counting phase.
        if getattr(exc, "_benchmark_failure_phase", None) is None:
            note = f"Benchmark failure phase: {phase}"
            if callable(getattr(exc, "add_note", None)):
                exc.add_note(note)
                exc._benchmark_failure_phase = phase
            else:
                # Python 3.10 has no exception notes; an explicit cause keeps its complete traceback.
                error = RuntimeError(note)
                error._benchmark_failure_phase = phase
                raise error from exc
        raise


def measure(setup: Setup, spec: Optional[BenchmarkSpec] = None) -> Dict[str, Any]:
    """Run ``setup`` once on ``setup.devices`` fresh processes and return its record. Call from a process that has
    not touched the device: a context held here would count against the measured processes.

    ``spec`` defaults to the entry's ``ModelAttribute.benchmark``; one passed here must be picklable (module-level
    functions), as it is sent to the spawned processes.

    The record has ``status`` (``COMPLETED``, ``DEVICE_OUT_OF_MEMORY`` or ``HOST_OUT_OF_MEMORY``) and ``setup``; a
    completed one also ``parameters``, ``optimizer``, ``environment`` (rank 0's) and ``ranks``, one dict per rank:

    - ``tokens``, ``samples``: what the rank trains per step;
    - ``step_s``, ``forward_backward_s``: per timed step, its time and the time to the end of its backward;
    - ``losses``: every step's loss, warmup included;
    - ``memory``: bytes, peaks since the first step (allocator statistics only on a device);
    - ``timeline``: ``timeline.spans_from_trace`` of the profiled steps, or None;
    - ``device_count``: with ``BenchmarkSpec.count_on_device``, the FLOPs per token counted in one extra step on the
      device and the attention calls whose masks were not looked at (``counting.count_on_device``), else None;
    - ``device_used_at_start``: bytes of the device in use before the model was built, by any process.

    Device OOM records keep the original spawned exception in ``error`` and its ``failure_phase`` when available;
    ``reason`` stays the short summary used by maximum-search callers."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "record.json")
        try:
            spawn(_worker, setup.devices, setup=setup, spec=spec, path=path)
        except ProcessRaisedException as exc:
            if not _OUT_OF_MEMORY.search(str(exc)):
                raise
            error = str(exc)
            phase = _FAILURE_PHASE.search(error)
            return {
                "status": DEVICE_OUT_OF_MEMORY,
                "reason": "out of device memory",
                "failure_phase": phase.group(1) if phase else None,
                "error": error,
                "setup": asdict(setup),
            }
        except ProcessExitedException as exc:
            # killed by a signal: the host ran out of memory (an offloading plugin) and the kernel stopped it
            return {"status": HOST_OUT_OF_MEMORY, "reason": f"process exited ({exc})", "setup": asdict(setup)}
        with open(path) as f:
            return json.load(f)


def _worker(rank, world_size, port, setup, spec, path):
    # releases the process group on the way out, also when training raises (see the numerics kit)
    with worker_process_group(rank, world_size, port):
        spec = spec or spec_of(setup.entry)
        used_at_start = device_used()
        record = _train(spec, setup)
        record["device_used_at_start"] = used_at_start
        ranks = [None] * world_size
        # objects, not tensors: works with every backend (gloo, NCCL, HCCL) and keeps Python ints and floats exact
        dist.all_gather_object(ranks, record)
        if rank == 0:
            shared = {key: ranks[0].pop(key) for key in ("parameters", "optimizer")}
            for other in ranks[1:]:
                for key in shared:
                    other.pop(key)
            with open(path, "w") as f:
                json.dump(
                    {
                        "status": COMPLETED,
                        "setup": asdict(setup),
                        **shared,
                        "environment": environment(),
                        "ranks": ranks,
                    },
                    f,
                )


@_failure_phase("setup")
def _train(spec: BenchmarkSpec, setup: Setup) -> Dict[str, Any]:
    """This rank's raw record of ``setup``. Collective: all ranks must call it."""
    accelerator = get_accelerator()
    rank = dist.get_rank()
    torch.manual_seed(setup.seed)
    config = CONFIGS[setup.config]
    device = accelerator.get_current_device()

    plugin = None
    if config.plugin_fn is not None:
        policy = {"custom_policy": spec.shardformer_policy()} if config.takes_policy and spec.shardformer_policy else {}
        plugin = config.plugin_fn(**policy)
    tp_size, tp_rank, dp_rank = parallel_coordinates(config, plugin, rank)

    model = spec.build(setup.size, setup.implementation, pretrained=setup.weights == PRETRAINED)
    if setup.gradient_checkpointing:
        # non-reentrant: the variant HuggingFace recommends and every plugin of this tool supports
        spec.checkpointing_fn(model, True)
    model.train()
    parameters = sum(p.numel() for p in model.parameters())
    generator = torch.Generator().manual_seed(setup.seed + dp_rank)
    batch = spec.batch_fn(model, setup.micro_batch, setup.seq_len, generator)
    tokens = spec.tokens_fn(batch)
    batch_sha256 = batch_identity(batch, tp_rank, dp_rank) if config.moe else None
    if plugin is not None:
        booster = Booster(plugin=plugin, mixed_precision=config.mixed_precision)
        trainable = [p for p in model.parameters() if p.requires_grad]
        name = for_cpu(setup.optimizer) if config.cpu_optimizer else setup.optimizer
        optimizer = make_optimizer(plugin, partial(build_optimizer, name, lr=setup.lr), trainable)
        optimizer_name = type(optimizer).__name__
        model, optimizer, *_ = booster.boost(model, optimizer)

        def backward(loss):
            booster.backward(loss, optimizer)

    else:
        model = config.wrap_fn(model, device)
        optimizer = build_optimizer(setup.optimizer, [p for p in model.parameters() if p.requires_grad], setup.lr)
        optimizer_name = type(optimizer).__name__

        def backward(loss):
            loss.backward()

    path = moe_path(plugin, model, optimizer) if config.moe else None
    calls_before = kernel_calls(model) if config.moe else {}
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    # on the CPU every operation has finished when it returns; its accelerator has no synchronize() and no allocator
    # statistics
    on_cpu = accelerator.name == "cpu"
    synchronize = (lambda: None) if on_cpu else accelerator.synchronize
    if not on_cpu:
        synchronize()
        setup_allocated = accelerator.memory_allocated()
        accelerator.reset_peak_memory_stats()
    step_s, forward_backward_s, losses = [], [], []

    def train_step(step: int):
        synchronize()
        start = time.perf_counter()
        # names each step in a profiler trace, on the host and the device timeline
        with torch.profiler.record_function(f"{timeline.STEP_ANNOTATION}{step}"):
            loss = spec.loss_fn(model, batch)
            backward(loss)
            synchronize()
            backward_end = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad()
        synchronize()
        end = time.perf_counter()
        step_s.append(end - start)
        forward_backward_s.append(backward_end - start)
        losses.append(loss.detach().float().item())

    with _failure_phase("training"):
        for step in range(setup.warmup_steps + setup.timed_steps):
            train_step(step)
    execution = validate_moe_execution(model, calls_before) if config.moe else None
    memory = _memory(accelerator, setup_allocated) if not on_cpu else {}
    memory["host_rss_peak"] = _host_rss_peak()
    spans = None
    if setup.profile_steps:
        first = setup.warmup_steps + setup.timed_steps
        with _failure_phase("profiling"):
            spans = timeline.profile(
                accelerator.name, lambda: [train_step(first + i) for i in range(setup.profile_steps)]
            )
    device_count = None
    if spec.count_on_device:
        # one more step, untimed and after everything else: counting slows it down
        last = setup.warmup_steps + setup.timed_steps + setup.profile_steps
        with _failure_phase("flops_counting"):
            flops, unseen = count_on_device(lambda: train_step(last), spec.flop_formulas)
        device_count = {"per_token": flops / tokens, "unseen_masks": unseen}
    timed = slice(setup.warmup_steps, setup.warmup_steps + setup.timed_steps)
    return {
        "parameters": parameters,
        "optimizer": optimizer_name,
        "tokens": tokens,
        "samples": setup.micro_batch,
        "tp_size": tp_size,
        "tp_rank": tp_rank,
        "dp_rank": dp_rank,
        "batch_sha256": batch_sha256,
        "moe_path": path,
        # Successful host dispatches, not a substitute for the separately recorded device timeline.
        "moe_execution": execution,
        "step_s": step_s[timed],
        "forward_backward_s": forward_backward_s[timed],
        "losses": losses[: setup.warmup_steps + setup.timed_steps],
        "memory": memory,
        "timeline": spans,
        "device_count": device_count,
    }


def _memory(accelerator, setup_allocated: int) -> Dict[str, int]:
    """Peak allocator statistics since the first step, and an estimate of the device-side peak (``nvidia-smi`` /
    ``npu-smi``): the allocator's reserved peak plus what the process holds outside the allocator (context,
    communication buffers), measured now as device usage minus currently reserved memory. Other processes on the same
    device count too, which is why the device should be idle."""
    accelerator.synchronize()
    reserved_now = accelerator.memory_reserved()
    free, total = getattr(torch, accelerator.name).mem_get_info()
    outside_allocator = max(total - free - reserved_now, 0)
    return {
        "setup_allocated": setup_allocated,
        "allocated_peak": accelerator.max_memory_allocated(),
        "reserved_peak": accelerator.max_memory_reserved(),
        "device_peak": accelerator.max_memory_reserved() + outside_allocator,
        "device_total": total,
    }


def _host_rss_peak() -> int:
    # ru_maxrss is in KiB on Linux and in bytes on macOS
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class NotCompleted(RuntimeError):
    """A run that ran out of device or host memory, which has no metrics."""

    def __init__(self, record: Dict[str, Any]):
        detail = record["reason"]
        if record.get("failure_phase"):
            detail += f" (phase: {record['failure_phase']})"
        if record.get("error"):
            detail += f"\n{record['error']}"
        super().__init__(f"{record['setup']} did not complete: {detail}")
        self.record = record


def completed(record: Dict[str, Any]) -> bool:
    return record["status"] == COMPLETED


def require_completed(records: List[Dict[str, Any]]) -> None:
    for record in records:
        if not completed(record):
            raise NotCompleted(record)
