"""The device timeline of profiled steps: when each step ran, and when communication and other kernels ran in it.

Kept as time intervals (overlapping kernels merged into one interval), not as shares: ``metrics.parallel`` derives the
communication shares from them, so both devices share one definition of the metric and only the reading differs.

CUDA and Ascend, through separate readers, because the two traces say the same thing differently:

- CUDA: the profiler projects the step annotation onto the device timeline as ``gpu_user_annotation``, and kernels are
  ``cat == "kernel"`` named after NCCL. Both are read directly.
- Ascend (``torch_npu.profiler``): the trace is a bare JSON array, the annotation stays host-side as ``cpu_op``, and
  device tasks live in processes named by metadata. Each device task is linked to the host call that launched it by an
  ``async_npu`` flow, which is what attributes it to a step. Communication is its own process, named ``hcom_*``.
"""

import json
import os
import tempfile
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

# profiler range of step i (warmup included): f"{STEP_ANNOTATION}{i}"
STEP_ANNOTATION = "benchmark/step"
# what NCCL names its kernels, in the CUDA trace's `kernel` category
COMMUNICATION_KERNELS = ("nccl",)

# Ascend: processes the trace's metadata names, and the task types that count as compute. HCCL tasks are not named
# "hccl" anywhere on the device timeline -- they are `hcom_*` in a process of their own -- so they are recognized by
# the process, not by the name. The sync markers (EVENT_WAIT, EVENT_RECORD) and the copies (SDMA) are not compute,
# which is what keeps `compute` the same thing it is on CUDA, where `kernel` excludes memcpy.
NPU_DEVICE_PROCESS = "Ascend Hardware"
NPU_COMMUNICATION_PROCESS = "Communication"
NPU_COMPUTE_TASK_PREFIX = "KERNEL_"
# the profiler's own overlap analysis, read only to cross-check what this module derives
NPU_OVERLAP_PROCESS = "Overlap Analysis"

Span = Tuple[float, float]


def union(spans: Sequence[Span]) -> List[Span]:
    """``spans`` sorted, with overlapping and touching ones merged."""
    merged: List[List[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(span) for span in merged]


def spans_from_trace(events: List[Dict[str, Any]]) -> Dict[str, List[Span]]:
    """From a Chrome trace: each step's range on the device timeline (its ``STEP_ANNOTATION``), and the device time in
    which communication kernels and other kernels ran, in microseconds."""
    steps = [
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("cat") == "gpu_user_annotation" and e.get("name", "").startswith(STEP_ANNOTATION)
    ]
    if not steps:
        raise ValueError("the trace has no profiled steps")
    communication, compute = [], []
    for e in events:
        if e.get("cat") != "kernel":
            continue
        span = (e["ts"], e["ts"] + e["dur"])
        is_communication = any(word in e.get("name", "").lower() for word in COMMUNICATION_KERNELS)
        (communication if is_communication else compute).append(span)
    return {"steps": sorted(steps), "communication": union(communication), "compute": union(compute)}


def _npu_processes(events: List[Dict[str, Any]]) -> Dict[int, str]:
    """``pid`` to process name, from the trace's metadata events. The Ascend trace identifies its timelines this way
    rather than by a category, so the device, communication and overlap timelines can only be told apart here."""
    return {
        e["pid"]: (e.get("args") or {}).get("name")
        for e in events
        if e.get("ph") == "M" and e.get("name") == "process_name"
    }


def _npu_lanes(events: List[Dict[str, Any]]) -> Dict[Tuple[int, int], str]:
    """``(pid, tid)`` to thread name, for the overlap analysis' four lanes."""
    return {
        (e["pid"], e["tid"]): (e.get("args") or {}).get("name")
        for e in events
        if e.get("ph") == "M" and e.get("name") == "thread_name"
    }


def _span(event: Dict[str, Any]) -> Span:
    # the Ascend trace writes ts as a string, to keep nanosecond digits a float would round away
    start = float(event["ts"])
    return (start, start + event["dur"])


def spans_from_npu_trace(events: List[Dict[str, Any]]) -> Dict[str, List[Span]]:
    """From an Ascend Chrome trace: each step's range on the device timeline, and the device time in which
    communication and other kernels ran, in microseconds -- the same three keys ``spans_from_trace`` returns.

    The step ranges are not in the trace. What is in it is a host-side ``cpu_op`` annotation per step and, for every
    device task, an ``async_npu`` flow from the host call that launched it. A task belongs to the step whose
    annotation contains the host end of its flow, and a step's range on the device is from the first of its tasks to
    the last. This is why the annotation being host-side is not a blocker: the flow carries the projection the CUDA
    profiler does for us.
    """
    processes = _npu_processes(events)
    device_pids = {pid for pid, name in processes.items() if name == NPU_DEVICE_PROCESS}
    communication_pids = {pid for pid, name in processes.items() if name == NPU_COMMUNICATION_PROCESS}
    if not device_pids:
        raise ValueError(f"the trace has no {NPU_DEVICE_PROCESS!r} process: it is not an Ascend trace")

    # device tasks, indexed where a flow's device end points: (pid, tid, ts)
    tasks: Dict[Tuple[int, int, float], Dict[str, Any]] = {}
    for e in events:
        if e.get("ph") == "X" and e.get("pid") in device_pids | communication_pids:
            tasks[(e["pid"], e["tid"], float(e["ts"]))] = e

    starts = {e["id"]: e for e in events if e.get("cat") == "async_npu" and e.get("ph") == "s"}
    ends = {e["id"]: e for e in events if e.get("cat") == "async_npu" and e.get("ph") == "f"}

    annotations = sorted(
        (
            e
            for e in events
            if e.get("ph") == "X" and str(e.get("name", "")).startswith(STEP_ANNOTATION) and e.get("cat") == "cpu_op"
        ),
        key=lambda e: float(e["ts"]),
    )
    if not annotations:
        raise ValueError("the trace has no profiled steps")

    steps: List[Span] = []
    for annotation in annotations:
        host_start, host_end = _span(annotation)
        launched = [
            tasks[(end["pid"], end["tid"], float(end["ts"]))]
            for flow, start in starts.items()
            if host_start <= float(start["ts"]) <= host_end
            and (end := ends.get(flow)) is not None
            and (end["pid"], end["tid"], float(end["ts"])) in tasks
        ]
        if not launched:
            # a step whose host annotation launched nothing we can place on the device: better to say so than to
            # report a share of a step range that is partly guessed
            raise ValueError(f"no device task is linked to {annotation['name']!r}")
        spans = [_span(task) for task in launched]
        steps.append((min(start for start, _ in spans), max(end for _, end in spans)))

    communication, compute = [], []
    for task in tasks.values():
        if task["pid"] in communication_pids:
            communication.append(_span(task))
        elif str((task.get("args") or {}).get("Task Type", "")).startswith(NPU_COMPUTE_TASK_PREFIX):
            compute.append(_span(task))
    return {"steps": sorted(steps), "communication": union(communication), "compute": union(compute)}


def npu_overlap_analysis(events: List[Dict[str, Any]]) -> Dict[str, float]:
    """Total microseconds per lane of the Ascend profiler's own overlap analysis (``Computing``, ``Communication``,
    ``Communication(Not Overlapped)``, ``Free``).

    Not what the reports use -- ``metrics.parallel`` derives the shares from ``spans_from_npu_trace`` so that both
    devices share one definition. It is here to check that derivation against the profiler's: the lane totals should
    equal what this module unions, and ``Communication(Not Overlapped)`` should equal the exposed share's length.
    """
    processes = _npu_processes(events)
    lanes = _npu_lanes(events)
    overlap = {pid for pid, name in processes.items() if name == NPU_OVERLAP_PROCESS}
    totals: Dict[str, float] = {}
    for e in events:
        if e.get("ph") == "X" and e.get("pid") in overlap:
            lane = lanes.get((e["pid"], e["tid"]), "?")
            totals[lane] = totals.get(lane, 0.0) + e["dur"]
    return totals


def _trace_events(path: str) -> List[Dict[str, Any]]:
    """The events of a Chrome trace. CUDA writes ``{"traceEvents": [...]}``; Ascend writes the bare array."""
    with open(path) as f:
        trace = json.load(f)
    return trace["traceEvents"] if isinstance(trace, dict) else trace


def profile(device: str, run_steps: Callable[[], None]) -> Optional[Dict[str, Any]]:
    """Run ``run_steps()`` under the profiler and return this rank's step and kernel spans; on a device whose profiler
    is not read, run them unprofiled and return None."""
    if device == "cuda":
        profiler_api = torch.profiler
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        read_spans = spans_from_trace
    elif device == "npu":
        import torch_npu

        profiler_api = torch_npu.profiler
        activities = [torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU]
        read_spans = spans_from_npu_trace
    else:
        run_steps()
        return None

    trace_root = os.environ.get("COLOSSAL_BENCHMARK_TRACE_DIR")
    with ExitStack() as stack:
        if trace_root:
            os.makedirs(trace_root, exist_ok=True)
            directory = tempfile.mkdtemp(prefix=f"{device}-", dir=os.path.abspath(trace_root))
        else:
            directory = stack.enter_context(tempfile.TemporaryDirectory())
        path = os.path.join(directory, "trace.json")
        options = {"activities": activities}
        if device == "npu":
            # The default NPU profiler writes raw data under cwd/export_only_prof_dir. Select our per-rank directory
            # through its public handler; analysis is done once by the explicit Chrome export after stop.
            options["on_trace_ready"] = profiler_api.tensorboard_trace_handler(directory, analyse_flag=False)
        # Ascend parses raw data when the profiler context exits; export afterwards on both devices.
        with profiler_api.profile(**options) as profiler:
            run_steps()
        profiler.export_chrome_trace(path)
        spans = read_spans(_trace_events(path))
        if trace_root:
            spans["trace_file"] = path
        return spans
