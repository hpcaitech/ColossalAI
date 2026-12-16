"""Exercise the 910B capacity gate without an accelerator."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_idle_npus


class CapacityGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lock = self.root / "pool.lock"
        self.output = self.root / "output.txt"
        self.summary = self.root / "summary.md"

    def run_gate(self, chosen, *extra):
        argv = [
            "--lock",
            str(self.lock),
            "--github-output",
            str(self.output),
            "--summary",
            str(self.summary),
            *extra,
        ]
        stdout = io.StringIO()
        with patch.object(check_idle_npus, "choose_cards", return_value=chosen), redirect_stdout(stdout):
            code = check_idle_npus.main(argv)
        return code, stdout.getvalue()

    def test_available_boards_are_reported_and_published_as_outputs(self):
        code, printed = self.run_gate([4, 5], "--devices", "2")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["idle_npu_indices"], [4, 5])
        outputs = self.output.read_text()
        self.assertIn("ready=true", outputs)
        self.assertIn("devices=4,5", outputs)
        self.assertIn("`[4, 5]`", self.summary.read_text())

    def test_a_busy_host_is_not_reported_as_a_pull_request_failure(self):
        code, _ = self.run_gate([4], "--devices", "2")
        self.assertEqual(code, check_idle_npus.NO_CAPACITY)
        self.assertIn("ready=false", self.output.read_text())
        summary = self.summary.read_text()
        self.assertIn("not a failure of the pull request", summary)

    def test_launcher_mode_prints_only_the_indices(self):
        code, printed = self.run_gate([6], "--devices", "1", "--print-devices", "--no-lock")
        self.assertEqual(code, 0)
        self.assertEqual(printed.strip(), "6")

    def test_launcher_mode_prints_nothing_when_capacity_is_short(self):
        code, printed = self.run_gate([], "--devices", "1", "--print-devices", "--no-lock")
        self.assertEqual(code, check_idle_npus.NO_CAPACITY)
        self.assertEqual(printed.strip(), "")

    def test_no_lock_leaves_the_pool_lock_untouched(self):
        self.run_gate([0], "--devices", "1", "--no-lock")
        self.assertFalse(self.lock.exists())

    def test_an_unreadable_pool_fails_without_taking_a_board(self):
        code, printed = self.run_gate([0], "--devices", "1", "--pool", "4;5")
        self.assertEqual(code, 1)
        self.assertIn("error", json.loads(printed))

    def test_the_gate_refuses_to_run_without_a_lock_or_an_explicit_waiver(self):
        with patch.dict(check_idle_npus.os.environ, {}, clear=True), self.assertRaises(SystemExit) as caught:
            check_idle_npus.main(["--devices", "1"])
        self.assertEqual(caught.exception.code, 2)

    def test_fewer_than_one_board_is_rejected(self):
        with self.assertRaises(SystemExit):
            check_idle_npus.main(["--devices", "0", "--no-lock"])


if __name__ == "__main__":
    unittest.main()
