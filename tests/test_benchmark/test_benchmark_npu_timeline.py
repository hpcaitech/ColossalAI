"""The Ascend reader of ``runner/timeline.py``.

The trace samples are stated here rather than captured from a profiler, so these do not pass vacuously on a machine
without an Ascend device, and so that a change in what the reader expects shows up as a change in this file. Their
shape is from a real ``torch_npu.profiler`` trace (CANN 9.1.0, torch_npu 2.13.0rc1, 910B2): a bare JSON array, ts as
a string, processes named by metadata, device tasks linked to their host call by an ``async_npu`` flow.
"""

import pytest

from tests.kit.benchmark.metrics.parallel import communication_shares
from tests.kit.benchmark.runner.timeline import npu_overlap_analysis, spans_from_npu_trace

DEVICE_PID, COMMUNICATION_PID, OVERLAP_PID, HOST_PID = 900, 901, 902, 100


def metadata():
    return [
        {"ph": "M", "name": "process_name", "pid": HOST_PID, "tid": 0, "args": {"name": "Python"}},
        {"ph": "M", "name": "process_name", "pid": DEVICE_PID, "tid": 0, "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "name": "process_name", "pid": COMMUNICATION_PID, "tid": 0, "args": {"name": "Communication"}},
        {"ph": "M", "name": "process_name", "pid": OVERLAP_PID, "tid": 0, "args": {"name": "Overlap Analysis"}},
        {"ph": "M", "name": "thread_name", "pid": DEVICE_PID, "tid": 1, "args": {"name": "Stream 1"}},
        {
            "ph": "M",
            "name": "thread_name",
            "pid": COMMUNICATION_PID,
            "tid": 0,
            "args": {"name": "Group g Communication"},
        },
        {"ph": "M", "name": "thread_name", "pid": OVERLAP_PID, "tid": 0, "args": {"name": "Computing"}},
        {"ph": "M", "name": "thread_name", "pid": OVERLAP_PID, "tid": 1, "args": {"name": "Communication"}},
        {
            "ph": "M",
            "name": "thread_name",
            "pid": OVERLAP_PID,
            "tid": 2,
            "args": {"name": "Communication(Not Overlapped)"},
        },
        {"ph": "M", "name": "thread_name", "pid": OVERLAP_PID, "tid": 3, "args": {"name": "Free"}},
    ]


def annotation(name, ts, dur):
    return {"ph": "X", "cat": "cpu_op", "name": name, "pid": HOST_PID, "tid": HOST_PID, "ts": str(ts), "dur": dur}


def task(flow, host_ts, ts, dur, name="aclnnMatmul", task_type="KERNEL_AICORE", pid=DEVICE_PID, tid=1):
    """A device task and the ``async_npu`` flow that links it to the host call at ``host_ts``."""
    return [
        {
            "ph": "s",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": flow,
            "pid": HOST_PID,
            "tid": HOST_PID,
            "ts": str(host_ts),
        },
        {"ph": "f", "cat": "async_npu", "name": "torch_to_npu", "id": flow, "pid": pid, "tid": tid, "ts": str(ts)},
        {"ph": "X", "name": name, "pid": pid, "tid": tid, "ts": str(ts), "dur": dur, "args": {"Task Type": task_type}},
    ]


def communication(flow, host_ts, ts, dur, name="hcom_allReduce__1_0_1"):
    # the Ascend trace gives HCCL tasks no task type and does not name them "hccl"
    return [
        {
            "ph": "s",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": flow,
            "pid": HOST_PID,
            "tid": HOST_PID,
            "ts": str(host_ts),
        },
        {
            "ph": "f",
            "cat": "async_npu",
            "name": "torch_to_npu",
            "id": flow,
            "pid": COMMUNICATION_PID,
            "tid": 0,
            "ts": str(ts),
        },
        {"ph": "X", "name": name, "pid": COMMUNICATION_PID, "tid": 0, "ts": str(ts), "dur": dur, "args": {}},
    ]


def one_step():
    """One step: 100us of compute, then 20us of communication of which the last 10us overlaps nothing."""
    return (
        metadata()
        + [annotation("benchmark/step0", 1000, 500)]
        + task(1, 1010, 5000, 100)
        + communication(2, 1020, 5090, 20)
    )


def test_a_step_range_comes_from_the_tasks_its_annotation_launched():
    spans = spans_from_npu_trace(one_step())
    # 5000 to 5110: the first task's start to the last task's end, on the device timeline, not the host's 1000-1500
    assert spans["steps"] == [(5000.0, 5110.0)]


def test_communication_is_recognized_by_its_process_not_its_name():
    spans = spans_from_npu_trace(one_step())
    assert spans["communication"] == [(5090.0, 5110.0)]
    # the name holds "hcom", not "hccl": matching COMMUNICATION_KERNELS against it would find nothing
    assert spans["compute"] == [(5000.0, 5100.0)]


def test_sync_markers_and_copies_are_not_compute():
    events = (
        metadata()
        + [annotation("benchmark/step0", 1000, 500)]
        + task(1, 1010, 5000, 100)
        + task(2, 1011, 5100, 5, name="SDMA", task_type="SDMA")
        + task(3, 1012, 5105, 1, name="EVENT_WAIT", task_type="EVENT_WAIT")
    )
    spans = spans_from_npu_trace(events)
    assert spans["compute"] == [(5000.0, 5100.0)]
    # they still count for the step's range: the device was busy with them
    assert spans["steps"] == [(5000.0, 5106.0)]


def test_the_shares_use_the_device_timeline():
    shares = communication_shares(spans_from_npu_trace(one_step()))
    # the step is 110us; communication 20us of it, of which 10us runs while compute does not
    assert shares["communication"] == pytest.approx(20 / 110)
    assert shares["exposed"] == pytest.approx(10 / 110)


def test_two_steps_are_told_apart_by_their_annotations():
    events = (
        metadata()
        + [annotation("benchmark/step0", 1000, 100), annotation("benchmark/step1", 2000, 100)]
        + task(1, 1010, 5000, 50)
        + task(2, 2010, 6000, 50)
    )
    assert spans_from_npu_trace(events)["steps"] == [(5000.0, 5050.0), (6000.0, 6050.0)]


def test_a_host_only_annotation_is_an_error_not_an_empty_step():
    """A step whose annotation launched nothing placeable is refused: a share of a partly guessed range is worse than
    no share."""
    events = metadata() + [annotation("benchmark/step0", 1000, 500)]
    with pytest.raises(ValueError, match="no device task is linked"):
        spans_from_npu_trace(events)


def test_a_trace_without_annotations_is_an_error():
    events = metadata() + task(1, 1010, 5000, 100)
    with pytest.raises(ValueError, match="no profiled steps"):
        spans_from_npu_trace(events)


def test_a_cuda_trace_is_refused_rather_than_read_as_empty():
    events = [{"ph": "X", "cat": "kernel", "name": "nccl_all_reduce", "pid": 1, "tid": 1, "ts": 0, "dur": 1}]
    with pytest.raises(ValueError, match="not an Ascend trace"):
        spans_from_npu_trace(events)


def test_the_overlap_analysis_is_read_for_cross_checking():
    events = one_step() + [
        {"ph": "X", "name": "Computing", "pid": OVERLAP_PID, "tid": 0, "ts": "5000", "dur": 100},
        {"ph": "X", "name": "Communication", "pid": OVERLAP_PID, "tid": 1, "ts": "5090", "dur": 20},
        {"ph": "X", "name": "Communication(Not Overlapped)", "pid": OVERLAP_PID, "tid": 2, "ts": "5100", "dur": 10},
        {"ph": "X", "name": "Free", "pid": OVERLAP_PID, "tid": 3, "ts": "5110", "dur": 5},
    ]
    totals = npu_overlap_analysis(events)
    assert totals == {"Computing": 100.0, "Communication": 20.0, "Communication(Not Overlapped)": 10.0, "Free": 5.0}
    # what this module derives agrees with what the profiler analyzed on its own
    shares = communication_shares(spans_from_npu_trace(events))
    step = 5110.0 - 5000.0
    assert shares["communication"] == pytest.approx(totals["Communication"] / step)
    assert shares["exposed"] == pytest.approx(totals["Communication(Not Overlapped)"] / step)


def test_timestamps_may_be_strings_or_numbers():
    """The Ascend trace writes ts as a string to keep digits a float would round; a number must work too."""
    events = metadata() + [annotation("benchmark/step0", 1000, 500)]
    events += task(1, 1010, 5000, 100)
    for event in events:
        if "ts" in event and isinstance(event["ts"], str):
            event["ts"] = float(event["ts"])
    assert spans_from_npu_trace(events)["steps"] == [(5000.0, 5100.0)]
