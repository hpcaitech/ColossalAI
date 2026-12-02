"""Exercise nightly resource selection and reporting without an accelerator."""

import fcntl
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from tests.kit import run_npu_nightly as nightly
from tests.kit import run_qwen_l1 as batch


class NightlyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lock = self.root / "pool.lock"
        self.output = self.root / "runs"
        self.argv = ["nightly", "--output-dir", str(self.output), "--lock", str(self.lock)]

    def test_busy_lock_defers_without_accessing_npus(self):
        with (
            self.lock.open("a") as holder,
            patch.object(nightly.sys, "argv", self.argv),
            patch.object(nightly, "missing_cxx_for_gdn", return_value=None),
            patch.object(nightly, "choose_cards") as choose,
        ):
            fcntl.flock(holder, fcntl.LOCK_EX)
            self.assertEqual(nightly.main(), 2)
            choose.assert_not_called()
        (run,) = self.output.iterdir()
        self.assertIn("Device pool lock is in use", (run / "summary.md").read_text())
        suites = ET.parse(run / "junit.xml").getroot().findall("testsuite")
        self.assertTrue(all(int(s.get("skipped")) for s in suites))
        self.assertTrue(set(nightly.BACKBONES) <= {s.get("name") for s in suites})

    def test_visible_pool_and_current_selection_forwarded(self):
        def execute(args, run, cards, selectors, lock, log, scratch):
            self.assertEqual(cards, [4])
            self.assertEqual(selectors, ["--qwen3-moe", "tests/kit/run_npu_ci.py::test_npu_bf16_step"])
            with self.lock.open("a") as contender, self.assertRaises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return 1

        argv = self.argv + ["--pool", "1,4,6", "--qwen3-moe", "tests/kit/run_npu_ci.py::test_npu_bf16_step"]
        with (
            patch.dict(nightly.os.environ, COLOSSAL_NPU_DEVICES="4,5", ASCEND_RT_VISIBLE_DEVICES="4,6"),
            patch.object(nightly.sys, "argv", argv),
            patch.object(nightly, "missing_cxx_for_gdn", return_value=None),
            patch.object(nightly, "choose_cards", return_value=[4]) as choose,
            patch.object(nightly, "run_suites", side_effect=execute),
        ):
            self.assertEqual(nightly.main(), 1)
        self.assertEqual(choose.call_args.args[1:], ({4}, 1))

    def test_gdn_without_a_cxx_toolchain_defers_before_taking_cards(self):
        argv = self.argv + ["--profile", "gdn"]
        with (
            patch.object(nightly.sys, "argv", argv),
            patch.object(nightly, "missing_cxx_for_gdn", return_value="no clang++, g++ or CC here"),
            patch.object(nightly, "choose_cards") as choose,
        ):
            self.assertEqual(nightly.main(), 2)
            choose.assert_not_called()
        (run,) = self.output.iterdir()
        summary = (run / "summary.md").read_text()
        self.assertIn("no clang++, g++ or CC here", summary)
        self.assertIn("--container", summary)

    def test_core_profile_and_container_runs_skip_the_toolchain_probe(self):
        for extra in (["--profile", "core"], ["--profile", "gdn", "--container"]):
            with (
                patch.object(nightly.sys, "argv", self.argv + extra),
                patch.object(nightly, "missing_cxx_for_gdn") as probe,
                patch.object(nightly, "choose_cards", return_value=[]),
            ):
                self.assertEqual(nightly.main(), 2)
                probe.assert_not_called()

    def test_missing_reports_and_partial_production_coverage(self):
        self.assertEqual(nightly.finish(self.root, 0, ""), 1)
        (self.root / "smoke").mkdir()
        (self.root / "smoke/junit.xml").write_text('<testsuite name="smoke"><testcase name="train"/></testsuite>')
        report = self.root / "l1/qwen-l1-abc"
        report.mkdir(parents=True)
        suites = ET.Element("testsuites")
        for name in nightly.BACKBONES:
            case = ET.SubElement(ET.SubElement(suites, "testsuite", name=name), "testcase", name="l1")
        ET.ElementTree(suites).write(report / "junit.xml")
        self.assertEqual(nightly.finish(self.root, 0, ""), 0)
        ET.SubElement(case, "skipped", message="No L1 pytest selector configured")
        ET.ElementTree(suites).write(report / "junit.xml")
        self.assertEqual(nightly.finish(self.root, 2, ""), 2)
        self.assertIn("No L1 pytest selector configured", (self.root / "summary.md").read_text())
        (self.root / "smoke/junit.xml").write_text('<testsuite name="pytest"/>')
        self.assertEqual(nightly.finish(self.root, 0, ""), 1)
        self.assertIn("No smoke cases reported", (self.root / "summary.md").read_text())


class CalibrationSelectionTests(unittest.TestCase):
    """--include-calibration must not hand pytest a path this checkout does not have."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_a_suite_with_nothing_to_run_reports_why(self):
        suite, seconds = batch.run_suite("qwen3_calibration", [], self.root, self.root, "Not in this checkout")
        self.assertEqual(seconds, 0.0)
        skipped = suite.find("testcase/skipped")
        self.assertIsNotNone(skipped)
        self.assertEqual(skipped.get("message"), "Not in this checkout")

    def _batch_with_calibration(self, calibration):
        """Run the batch in-process with CALIBRATION pointed at a repo-relative path we choose.

        Which half of --include-calibration runs depends on whether that path is in the
        checkout, so the test states the path instead of reading the real tree. The
        calibration suite is on npu/dev now, and a test that asserted its absence flipped
        meaning the day it landed.
        """
        argv = ["batch", "--output-dir", str(self.root), "--include-calibration"]
        real_run_suite = batch.run_suite
        started = []

        def record(name, selectors, output, scratch, missing=batch.NO_SELECTOR):
            # argparse's append action leaves an unused backbone at None rather than [].
            started.append((name, list(selectors or [])))
            # Report every suite as having nothing to run, so no pytest is ever started.
            return real_run_suite(name, [], output, scratch, missing)

        with (
            patch.object(sys, "argv", argv),
            patch.object(batch, "CALIBRATION", calibration),
            patch.object(batch, "run_suite", record),
        ):
            status = batch.main()
        summary = next(self.root.glob("qwen-l1-*/summary.md")).read_text()
        return status, summary, started

    def test_include_calibration_skips_instead_of_running_a_missing_file(self):
        # The flag used to append the path whether or not the checkout had it, so pytest exited
        # 4 and the batch reported the opaque "No pytest cases reported" against a file nobody
        # could find.
        missing = "tests/test_booster/test_plugin/test_not_in_this_checkout.py"
        self.assertFalse((batch.REPO_ROOT / missing).is_file())
        status, summary, started = self._batch_with_calibration(missing)
        self.assertEqual(status, 2)
        self.assertIn(f"Calibration suite not in this checkout: {missing}", summary)
        self.assertIn("| qwen3_calibration | skipped |", summary)
        # pytest must not have been handed the path at all.
        self.assertIn(("qwen3_calibration", []), started)

    def test_include_calibration_runs_the_file_once_the_checkout_has_it(self):
        # The other half, and the state npu/dev is in now: the selector has to reach the suite.
        present = "tests/kit/run_qwen_l1.py"
        self.assertTrue((batch.REPO_ROOT / present).is_file())
        _, _, started = self._batch_with_calibration(present)
        self.assertIn(("qwen3_calibration", [present]), started)


if __name__ == "__main__":
    unittest.main()
