#!/usr/bin/env python3
"""Turn an NPU run's JUnit file into the job summary a reviewer reads on the pull request.

A reviewer should not have to download an artifact to find out whether the card
test passed, so the counts go in the step summary and a failure brings its own
message with it.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HEADER = "| Suite | Tests | Passed | Failed | Errors | Skipped | Time (s) |"
RULE = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
MAX_DETAIL = 2000


def counts(suite):
    cases = suite.findall("testcase")
    failed = len(suite.findall("testcase/failure"))
    errors = len(suite.findall("testcase/error"))
    skipped = len(suite.findall("testcase/skipped"))
    return {
        "tests": len(cases),
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "passed": len(cases) - failed - errors - skipped,
        "time": suite.get("time") or "0",
    }


def suites(root):
    return [root] if root.tag == "testsuite" else root.findall(".//testsuite")


def failures(suite):
    for case in suite.findall("testcase"):
        for problem in (*case.findall("failure"), *case.findall("error")):
            name = f"{case.get('classname') or ''}::{case.get('name') or ''}".strip(":")
            text = (problem.get("message") or problem.text or "").strip()
            yield name, text[:MAX_DETAIL]


def reports(paths):
    """A run writes smoke/junit.xml, and selected/ or l1/ when a selector was asked for, so a
    caller passes the results directory and this finds whatever the run actually produced."""
    found = []
    for path in paths:
        if path.is_dir():
            found += sorted(path.rglob("junit.xml"))
        elif path.is_file():
            found.append(path)
    return found


def render(roots, title, devices=None):
    lines = [f"## {title}", ""]
    if devices:
        lines += [f"Boards used: `{devices}`", ""]
    lines += [HEADER, RULE]
    detail = []
    unreadable = []
    total = {"tests": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for name, root in roots:
        if root is None:
            unreadable.append(name)
            continue
        for suite in suites(root):
            value = counts(suite)
            for key in total:
                total[key] += value[key]
            lines.append(
                "| {} | {tests} | {passed} | {failed} | {errors} | {skipped} | {time} |".format(
                    suite.get("name") or "(unnamed)", **value
                )
            )
            for case, text in failures(suite):
                detail += [
                    f"<details><summary><code>{case}</code></summary>",
                    "",
                    "```",
                    text,
                    "```",
                    "",
                    "</details>",
                    "",
                ]
    if total["tests"] == 0 and not unreadable:
        lines += ["", "No test cases were reported."]
    for name in unreadable:
        lines += ["", f"`{name}` could not be read."]
    if detail:
        lines += ["", "### Failures", ""] + detail
    return "\n".join(lines) + "\n", total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit", type=Path, nargs="+", help="JUnit files, or directories holding them")
    parser.add_argument("--title", default="Ascend 910B run")
    parser.add_argument("--devices", default="")
    parser.add_argument("--summary", type=Path, help="Defaults to GITHUB_STEP_SUMMARY")
    args = parser.parse_args(argv)

    found = reports(args.junit)
    if not found:
        asked = ", ".join(f"`{path}`" for path in args.junit)
        text = f"## {args.title}\n\nNo JUnit file was produced under {asked}.\n"
        total = {"tests": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    else:
        roots = []
        for path in found:
            try:
                roots.append((path.name, ET.parse(path).getroot()))
            except ET.ParseError:
                roots.append((path.name, None))
        text, total = render(roots, args.title, args.devices)

    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(text)
    else:
        sys.stdout.write(text)
    return 1 if total["failed"] or total["errors"] else 0


if __name__ == "__main__":
    import os

    default = os.environ.get("GITHUB_STEP_SUMMARY")
    argv = sys.argv[1:]
    if default and not any(arg.startswith("--summary") for arg in argv):
        argv += ["--summary", default]
    sys.exit(main(argv))
