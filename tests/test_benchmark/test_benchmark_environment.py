"""Self-tests of what a run records about an Ascend machine.

The samples below are npu-smi 25.2.1 output copied from a 910B2, trimmed to the blocks that carry recorded fields.
They are written out here rather than read from the host: a test that shells out to npu-smi passes or fails on the
machine it happens to run on, and would pass vacuously on a machine that has no npu-smi at all."""

import pytest

from tests.kit.benchmark.runner.environment import _physical_board, parse_npu_smi

BOARD = """\
\tNPU ID                         : 4
\tProduct Name                   : IT21HMDC_Bin5
\tManufacturer                   : Huawei
\tSerial Number                  : 1024A7342974
\tSoftware Version               : 25.2.1
\tFirmware Version               : NA
\tPCIe Bus Info                  : 0000:01:00.0
\tChip Count                     : 1
"""

COMMON = """\
\tNPU ID                         : 4
\tChip Count                     : 1

\tChip ID                        : 0
\tMemory Usage Rate(%)           : 0
\tHBM Usage Rate(%)              : 5
\tAicore Usage Rate(%)           : 0
\tAicore Freq(MHZ)               : 1800
\tAicore curFreq(MHZ)            : 800
\tAicore Count                   : 24
\tTemperature(C)                 : 41
\tNPU Real-time Power(W)         : 98.5

\tChip Name                      : mcu
\tTemperature(C)                 : 42
\tNPU Real-time Power(W)         : 1.0
"""


def test_the_board_query_carries_the_driver_version():
    assert parse_npu_smi(BOARD) == {"driver": "25.2.1"}


def test_the_common_query_carries_the_nominal_clock_and_the_core_count():
    assert parse_npu_smi(COMMON) == {"max_sm_clock": "1800", "aicore_count": "24"}


def test_the_moving_figures_are_not_recorded():
    """environment() runs once the timed steps are over and the board is back at idle, so npu-smi's current clock
    and drawn power would be idle readings. Logging an idle 800 MHz beside a throughput number reads as evidence
    that the board did not throttle, which is the opposite of what such a sample can show."""
    recorded = parse_npu_smi(COMMON)
    assert "800" not in recorded.values() and "98.5" not in recorded.values()


def test_the_first_occurrence_of_a_field_wins():
    """_npu_smi merges two queries, and npu-smi prints a block per chip within one of them, so a name can appear
    more than once; the accelerator's own block comes first."""
    repeated = "\tAicore Freq(MHZ)               : 1800\n\tAicore Freq(MHZ)               : 400\n"
    assert parse_npu_smi(repeated) == {"max_sm_clock": "1800"}


def test_lines_that_are_not_name_value_pairs_are_ignored():
    assert parse_npu_smi("+------+\n| NPU  |\n+------+\n") == {}


def test_an_unknown_field_is_not_recorded():
    assert parse_npu_smi("\tHBM Capacity(MB)               : 65536\n") == {}


@pytest.mark.parametrize(
    ("visible", "index", "expected"),
    [
        ("4,5", 0, 4),
        ("4,5", 1, 5),
        (" 6 , 7 ", 1, 7),
        # unset: the process sees every board and npu-smi already numbers them the same way
        ("", 3, 3),
        # a list too short for the index, or one naming boards by something other than a number, is not this
        # function's to diagnose: an environment capture falls back rather than failing the run it describes
        ("4", 1, 1),
        ("npu0,npu1", 0, 0),
    ],
)
def test_the_physical_board_follows_ascend_rt_visible_devices(monkeypatch, visible, index, expected):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    assert _physical_board(index) == expected


def test_the_physical_board_is_the_index_when_the_variable_is_absent(monkeypatch):
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    assert _physical_board(2) == 2
