"""Run the Qwen L1 pytest suites and save a JUnit file and a Markdown summary."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

BACKBONES = ("qwen3_moe", "qwen3_5", "qwen3_5_moe")
CALIBRATION = "tests/test_booster/test_plugin/test_qwen3_l1.py"
NO_SELECTOR = "No L1 pytest selector configured"
REPO_ROOT = Path(__file__).resolve().parents[2]


def add_result(suite, kind, name, message):
    case = ET.SubElement(suite, "testcase", classname=suite.get("name"), name=name, time="0")
    ET.SubElement(case, kind, message=message)


def run_suite(name, selectors, output, scratch, missing=NO_SELECTOR):
    suite = ET.Element("testsuite", name=name)
    if not selectors:
        add_result(suite, "skipped", "l1_suite", missing)
        return suite, 0.0

    started = time.monotonic()
    junit = scratch / f"{name}.xml"
    log = output / f"{name}.log"
    command = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--junitxml",
        str(junit),
        "-o",
        f"junit_suite_name={name}",
        "--",
        *selectors,
    ]
    # Use the same scratch directory for pytest and its child processes.
    env = dict(os.environ, TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    print(f"Running {name} (log: {log})", flush=True)
    with log.open("wb") as stream:
        result = subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)

    try:
        xml = ET.parse(junit).getroot()
        pytest_suite = xml if xml.tag == "testsuite" else xml.find("testsuite")
        if pytest_suite is not None:
            suite.extend(pytest_suite)
    except (OSError, ET.ParseError):
        pass

    if not suite.findall("testcase"):
        add_result(suite, "error", "l1_suite", f"No pytest cases reported (exit {result.returncode}); see {log.name}")
    elif result.returncode and not (suite.findall("testcase/failure") or suite.findall("testcase/error")):
        add_result(suite, "error", "l1_suite", f"pytest exited with code {result.returncode}; see {log.name}")

    return suite, time.monotonic() - started


def write_reports(results, output):
    junit = ET.Element("testsuites")
    rows = [
        "# Qwen L1 batch",
        "",
        "| Backbone | Status | Passed | Skipped | Failed | Errors | Time (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    details = []
    statuses = []
    for suite, duration in results:
        name = suite.get("name")
        tests = len(suite.findall("testcase"))
        skipped = len(suite.findall("testcase/skipped"))
        failures = len(suite.findall("testcase/failure"))
        errors = len(suite.findall("testcase/error"))
        passed = tests - skipped - failures - errors
        if failures or errors:
            status = "failed"
        elif skipped:
            status = "incomplete" if passed else "skipped"
        else:
            status = "passed"
        statuses.append(status)
        rows.append(f"| {name} | {status} | {passed} | {skipped} | {failures} | {errors} | {duration:.2f} |")

        for case in suite.findall("testcase"):
            for kind in ("failure", "error"):
                for issue in case.findall(kind):
                    case_name = f"{case.get('classname', name)}.{case.get('name', 'unknown')}"
                    message = issue.get("message", "").split("\n", 1)[0]
                    details.append(f"- `{name}` · `{case_name}` · {message}")
        if skipped:
            reasons = {issue.get("message", "Skipped") for issue in suite.findall("testcase/skipped")}
            details.append(f"- `{name}` · {', '.join(sorted(reasons))}")

        suite.attrib.update(
            tests=str(tests), skipped=str(skipped), failures=str(failures), errors=str(errors), time=f"{duration:.3f}"
        )
        junit.append(suite)

    ET.ElementTree(junit).write(output / "junit.xml", encoding="utf-8", xml_declaration=True)
    (output / "summary.md").write_text("\n".join([*rows, "", *details, ""]), encoding="utf-8")
    if "failed" in statuses:
        return 1
    return 0 if all(status == "passed" for status in statuses) else 2


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit status: 0 all suites passed, 1 failure or error, 2 skipped or incomplete coverage.",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Parent directory for this run's reports")
    parser.add_argument("--include-calibration", action="store_true", help="Also run the Qwen3 dense calibration suite")
    for name in BACKBONES:
        parser.add_argument(f"--{name.replace('_', '-')}", action="append", help="L1 pytest selector (repeatable)")
    args = parser.parse_args()

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="qwen-l1-", dir=output_root))
    selections = [(name, getattr(args, name), NO_SELECTOR) for name in BACKBONES]
    if args.include_calibration:
        # The calibration suite is only on the Qwen3 acceptance branch, so a CI checkout that
        # asks for it has nothing to run. Say which file is missing and let the run carry on with
        # the backbones: pytest would otherwise exit 4 on the unreadable path and report nothing
        # but "No pytest cases reported", and aborting here would cost the other suites too.
        # The row stays "skipped", so a caller that grades coverage still refuses to report green.
        if (REPO_ROOT / CALIBRATION).is_file():
            selections.append(("qwen3_calibration", [CALIBRATION], NO_SELECTOR))
        else:
            selections.append(
                ("qwen3_calibration", [], f"Calibration suite not in this checkout: {CALIBRATION}")
            )
    with tempfile.TemporaryDirectory(prefix="pytest-", dir=os.environ.get("TMPDIR") or output) as directory:
        scratch = Path(directory)
        results = [
            run_suite(name, selectors, output, scratch, missing) for name, selectors, missing in selections
        ]
    status = write_reports(results, output)
    print(f"L1 reports: {output / 'summary.md'} and {output / 'junit.xml'}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
