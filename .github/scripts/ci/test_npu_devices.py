"""Exercise the 910B2 idle-board rule without an accelerator."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.kit import npu_devices


def snapshot(card, compute=0, hbm=3430, health="OK", empty=True):
    return f"| {card} 910B2 | {health} | 100 38 0 / 0 |\n" f"| 0 | 0000:C1:00.0 | {compute} 0 / 0 {hbm} / 65536 |\n" + (
        f"| No running processes found in NPU {card} |\n" if empty else ""
    )


class IdleBoardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def select(self, first, second, pool, count, run=None):
        samples = [subprocess.CompletedProcess([], 0, stdout=s, stderr="") for s in (first, second)]
        with patch.object(npu_devices.subprocess, "run", side_effect=samples), patch.object(npu_devices.time, "sleep"):
            return npu_devices.choose_cards(run, pool, count)

    def test_two_snapshots_must_agree_on_health_utilization_memory_and_processes(self):
        first = "".join(snapshot(i) for i in range(6))
        second = (
            snapshot(0, compute=1)
            + snapshot(1, hbm=8192)
            + snapshot(2, health="Warning")
            + snapshot(3, empty=False)
            + snapshot(4)
            + snapshot(5)
            + snapshot(6)
        )
        self.assertEqual(self.select(first, second, {0, 1, 2, 3, 4, 6}, 2, run=self.root), [4])
        self.assertEqual((self.root / "npu-before-2.txt").read_text(), second)

    def test_a_board_busy_in_either_reading_is_refused(self):
        quiet = snapshot(0) + snapshot(1)
        for busy in (
            snapshot(0, compute=5) + snapshot(1),
            snapshot(0, hbm=20000) + snapshot(1),
            snapshot(0, health="Warning") + snapshot(1),
            snapshot(0, empty=False) + snapshot(1),
        ):
            with self.subTest(busy=busy):
                self.assertNotIn(0, self.select(busy, quiet, None, 8))
                self.assertNotIn(0, self.select(quiet, busy, None, 8))

    def test_selection_never_leaves_the_requested_pool(self):
        quiet = "".join(snapshot(i) for i in range(4))
        self.assertEqual(self.select(quiet, quiet, {2, 3}, 4), [2, 3])

    def test_no_more_boards_are_taken_than_asked_for(self):
        quiet = "".join(snapshot(i) for i in range(8))
        self.assertEqual(self.select(quiet, quiet, None, 2), [0, 1])

    def test_snapshots_are_not_written_when_no_directory_is_given(self):
        quiet = snapshot(0)
        self.assertEqual(self.select(quiet, quiet, None, 1), [0])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_an_unreadable_board_count_is_rejected_rather_than_guessed(self):
        for value in ("", "0,", "1,two", "-1", "0 1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    npu_devices.card_pool(value)

    def test_auto_means_every_board_is_allowed(self):
        self.assertIsNone(npu_devices.card_pool("auto"))
        self.assertEqual(npu_devices.card_pool("4,5"), {4, 5})


if __name__ == "__main__":
    unittest.main()
