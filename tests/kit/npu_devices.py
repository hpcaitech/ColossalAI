"""Decide which physical 910B2 boards are free enough for CI to take.

The nightly entry point and the pull request capacity gate both have to answer
the same question, and the reserved host is shared with other people's training
jobs, so the two must never answer it differently. Keep the rule here and let
both import it.
"""

import re
import subprocess
import time

# An idle 64 GiB board on the reserved host still reports about 3.4 GiB held by
# the driver, so "no memory in use" has to mean "no more than this".
RESIDENT_HBM_MB = 4096

# npu-smi prints the per-board summary over two lines: the first carries the
# board index, model and health, the second the AICore percentage and the
# HBM figures. Matching them together is what keeps a busy board from passing
# because its own second line was read against another board's first line.
BOARD_ROWS = re.compile(
    r"^\|\s*(\d+)\s+910B2\s*\|\s*OK\s*\|[^\n]*\n"
    r"\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*\d+\s*\|",
    re.MULTILINE,
)

QUIET_BOARD = re.compile(r"No running processes found in NPU (\d+)\b")


def idle_cards(snapshot):
    """Recognize the 910B2 npu-smi table and require an explicit empty process list."""
    quiet = set(QUIET_BOARD.findall(snapshot))
    rows = BOARD_ROWS.findall(snapshot)
    return {
        int(card) for card, compute, hbm in rows if card in quiet and int(compute) == 0 and int(hbm) <= RESIDENT_HBM_MB
    }


def card_pool(value):
    if value == "auto":
        return None
    if not re.fullmatch(r"(0|[1-9]\d*)(,(0|[1-9]\d*))*", value):
        raise ValueError(f"Expected auto or comma-separated physical NPU indices, got {value!r}")
    return set(map(int, value.split(",")))


def choose_cards(run, pool, count):
    """Return up to `count` boards idle in two readings two seconds apart.

    One reading cannot separate a board that is free from one between two steps
    of somebody else's job, so a board has to look free twice. `run` is a
    directory to keep the raw snapshots in, or None to not keep them.
    """
    samples = []
    for index in (1, 2):
        output = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
        if run is not None:
            (run / f"npu-before-{index}.txt").write_text(output.stdout + output.stderr)
        output.check_returncode()
        samples.append(idle_cards(output.stdout))
        if index == 1:
            time.sleep(2)
    available = samples[0] & samples[1]
    if pool is not None:
        available &= pool
    return sorted(available)[:count]
