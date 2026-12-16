"""Exercise the job summary a reviewer reads on the pull request."""

import tempfile
import unittest
from pathlib import Path

import summarize_npu_junit


def junit(body):
    return f'<?xml version="1.0"?>{body}'


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.summary = self.root / "summary.md"
        self.report = self.root / "junit.xml"

    def summarize(self, text, *extra):
        self.report.write_text(text, encoding="utf-8")
        code = summarize_npu_junit.main([str(self.report), "--summary", str(self.summary), *extra])
        return code, self.summary.read_text(encoding="utf-8")

    def test_passing_run_is_counted_and_reported_green(self):
        code, text = self.summarize(
            junit('<testsuite name="smoke" time="162.9"><testcase name="bf16"/><testcase name="gdn"/></testsuite>'),
            "--devices",
            "4,5",
        )
        self.assertEqual(code, 0)
        self.assertIn("| smoke | 2 | 2 | 0 | 0 | 0 | 162.9 |", text)
        self.assertIn("Boards used: `4,5`", text)

    def test_a_failure_brings_its_message_with_it(self):
        code, text = self.summarize(
            junit(
                '<testsuite name="smoke"><testcase classname="t" name="bf16">'
                '<failure message="allclose mismatch at rank 0"/></testcase></testsuite>'
            )
        )
        self.assertEqual(code, 1)
        self.assertIn("### Failures", text)
        self.assertIn("allclose mismatch at rank 0", text)
        self.assertIn("t::bf16", text)

    def test_skipped_cases_are_separated_from_passes(self):
        _, text = self.summarize(
            junit(
                '<testsuite name="qwen3_moe"><testcase name="l1_suite"><skipped message="no selector"/>'
                "</testcase></testsuite>"
            )
        )
        self.assertIn("| qwen3_moe | 1 | 0 | 0 | 0 | 1 |", text)

    def test_nested_suites_are_all_listed(self):
        _, text = self.summarize(
            junit(
                '<testsuites><testsuite name="a"><testcase name="x"/></testsuite>'
                '<testsuite name="b"><testcase name="y"/></testsuite></testsuites>'
            )
        )
        self.assertIn("| a | 1 | 1 |", text)
        self.assertIn("| b | 1 | 1 |", text)

    def test_an_empty_report_says_so_instead_of_looking_green(self):
        _, text = self.summarize(junit('<testsuite name="smoke"></testsuite>'))
        self.assertIn("No test cases were reported.", text)

    def test_a_missing_file_is_reported_rather_than_crashing_the_step(self):
        code = summarize_npu_junit.main([str(self.root / "absent.xml"), "--summary", str(self.summary)])
        self.assertEqual(code, 0)
        self.assertIn("No JUnit file was produced", self.summary.read_text(encoding="utf-8"))

    def test_an_unreadable_file_is_reported_rather_than_crashing_the_step(self):
        code, text = self.summarize("<testsuite><not closed>")
        self.assertEqual(code, 0)
        self.assertIn("could not be read", text)

    def test_a_results_directory_is_searched_for_every_report_the_run_wrote(self):
        # The container writes smoke/junit.xml, plus selected/ or l1/ when a selector was given,
        # so the workflow hands over the directory rather than guessing a filename.
        for name, suite in (("smoke", "smoke"), ("selected", "qwen3_l1")):
            report = self.root / name / "junit.xml"
            report.parent.mkdir()
            report.write_text(junit(f'<testsuite name="{suite}"><testcase name="x"/></testsuite>'), encoding="utf-8")
        code = summarize_npu_junit.main([str(self.root), "--summary", str(self.summary)])
        text = self.summary.read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertIn("| smoke | 1 | 1 |", text)
        self.assertIn("| qwen3_l1 | 1 | 1 |", text)

    def test_an_empty_results_directory_says_nothing_was_produced(self):
        code = summarize_npu_junit.main([str(self.root / "empty"), "--summary", str(self.summary)])
        self.assertEqual(code, 0)
        self.assertIn("No JUnit file was produced", self.summary.read_text(encoding="utf-8"))

    def test_errors_count_as_failures(self):
        code, text = self.summarize(
            junit('<testsuite name="smoke"><testcase name="bf16"><error message="driver gone"/></testcase></testsuite>')
        )
        self.assertEqual(code, 1)
        self.assertIn("driver gone", text)


if __name__ == "__main__":
    unittest.main()
