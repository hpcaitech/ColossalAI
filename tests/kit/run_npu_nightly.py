"""Run the Ascend smoke and three Qwen L1 suites once on currently idle 910B2s."""

import argparse
import fcntl
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from .run_npu_ci import missing_cxx_for_gdn
from .run_qwen_l1 import BACKBONES, REPO_ROOT, add_result, write_reports


def idle_cards(snapshot):
    """Recognize the 910B2 npu-smi table and require an explicit empty process list."""
    quiet = set(re.findall(r"No running processes found in NPU (\d+)\b", snapshot))
    rows = re.findall(
        r"^\|\s*(\d+)\s+910B2\s*\|\s*OK\s*\|[^\n]*\n"
        r"\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*\d+\s*\|",
        snapshot,
        re.MULTILINE,
    )
    # Idle 64 GiB boards on this host retain about 3.4 GiB of driver memory.
    return {int(card) for card, compute, hbm in rows if card in quiet and int(compute) == 0 and int(hbm) <= 4096}


def card_pool(value):
    if value == "auto":
        return None
    if not re.fullmatch(r"(0|[1-9]\d*)(,(0|[1-9]\d*))*", value):
        raise ValueError(f"Expected auto or comma-separated physical NPU indices, got {value!r}")
    return set(map(int, value.split(",")))


def choose_cards(run, pool, count):
    samples = []
    for index in (1, 2):
        output = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
        (run / f"npu-before-{index}.txt").write_text(output.stdout + output.stderr)
        output.check_returncode()
        samples.append(idle_cards(output.stdout))
        if index == 1:
            time.sleep(2)
    available = samples[0] & samples[1]
    if pool is not None:
        available &= pool
    return sorted(available)[:count]


def run_suites(args, run, cards, selectors, lock, log, scratch):
    env = dict(os.environ, COLOSSAL_NPU_PROFILE=args.profile, PYTHONDONTWRITEBYTECODE="1")
    devices = ",".join(map(str, cards))
    if args.container:
        env.update(COLOSSAL_NPU_DEVICES=devices, COLOSSAL_NPU_LOCK=lock.name, COLOSSAL_NPU_POOL_FD=str(lock.fileno()))
        command = [
            "bash",
            str(REPO_ROOT / ".github/scripts/ci/run_npu_container.sh"),
            str(run),
            "--qwen-l1",
            *selectors,
        ]
        result = subprocess.run(
            command, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)
        )
        if result.returncode == 2 and not any((run / "l1").glob("qwen-l1-*/junit.xml")):
            return 1
        return result.returncode

    env.update(
        ASCEND_RT_VISIBLE_DEVICES=devices,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TMPDIR=scratch,
        TMP=scratch,
        TEMP=scratch,
        XDG_CACHE_HOME=f"{scratch}/cache",
        TRITON_CACHE_DIR=f"{scratch}/triton",
        TORCH_EXTENSIONS_DIR=f"{scratch}/torch-extensions",
        ASCEND_WORK_PATH=f"{scratch}/ascend",
        ASCEND_CACHE_PATH=f"{scratch}/ascend-cache",
        ACL_OP_COMPILER_CACHE_DIR=f"{scratch}/ascend-cache",
    )
    python = [sys.executable, "-B", "-m"]
    smoke = [
        "tests.kit.run_npu_ci",
        "--smoke",
        "--profile",
        args.profile,
        "--devices",
        str(len(cards)),
        "--output",
        str(run / "smoke"),
    ]
    batch = ["tests.kit.run_qwen_l1", "--output-dir", str(run / "l1"), *selectors]
    for command in (smoke, batch):
        result = subprocess.run(
            python + command, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)
        )
        if result.returncode:
            return 1 if command is smoke else result.returncode
    return 0


def finish(run, exit_code, reason):
    results = []
    names = set()
    smoke_path = run / "smoke/junit.xml"
    try:
        for path in [smoke_path, *sorted((run / "l1").glob("qwen-l1-*/junit.xml"))]:
            if path.is_file():
                for suite in ET.parse(path).iter("testsuite"):
                    if suite.find("testcase") is None:
                        continue
                    if path == smoke_path:
                        suite.set("name", "smoke")
                    results.append((suite, float(suite.get("time", 0))))
                    names.add(suite.get("name"))
    except (ET.ParseError, OSError, ValueError) as error:
        exit_code, reason = 1, f"Could not read JUnit: {error}"
    if exit_code:
        suite = ET.Element("testsuite", name="nightly")
        # Exit 2 without a reason means the suites ran but coverage is incomplete, not a launcher fault.
        default = (
            "Incomplete coverage; see the backbone rows and run.log"
            if exit_code == 2
            else f"launcher exit {exit_code}; see run.log"
        )
        add_result(suite, "skipped" if exit_code == 2 else "error", "nightly_run", reason or default)
        results.append((suite, 0))
    if "smoke" not in names:
        suite = ET.Element("testsuite", name="smoke")
        add_result(
            suite,
            "skipped" if exit_code == 2 else "error",
            "npu_smoke",
            reason or "No smoke cases reported; see run.log",
        )
        results.append((suite, 0))
    for name in BACKBONES:
        if name not in names:
            suite = ET.Element("testsuite", name=name)
            add_result(
                suite,
                "skipped" if exit_code else "error",
                "l1_suite",
                reason or "Missing production L1 result; see run.log",
            )
            results.append((suite, 0))
    return write_reports(results, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--lock",
        type=Path,
        default=os.environ.get("COLOSSAL_NPU_LOCK"),
        help="Common host lock file for this physical device pool",
    )
    parser.add_argument(
        "--pool", default="auto", help="Allowed physical indices, or auto for all authorized local boards"
    )
    parser.add_argument("--devices", type=int, default=1, help="Number of simultaneously idle boards required")
    parser.add_argument("--profile", choices=("core", "gdn"), default="gdn")
    parser.add_argument("--container", action="store_true", help="Run in the pinned COLOSSAL_NPU_IMAGE")
    for name in BACKBONES:
        parser.add_argument(
            "--" + name.replace("_", "-"), action="append", default=[], help="Repeatable L1 pytest selector"
        )
    args = parser.parse_args()
    if not args.lock or args.devices < 1:
        parser.error("Set --lock (or COLOSSAL_NPU_LOCK) and a positive --devices count")
    try:
        pool = card_pool(args.pool)
        for key in ("COLOSSAL_NPU_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
            if os.environ.get(key):
                visible = card_pool(os.environ[key])
                if visible is not None:
                    pool = visible if pool is None else pool & visible
    except ValueError as error:
        parser.error(str(error))
    selectors = []
    for name in BACKBONES:
        for selector in getattr(args, name):
            filename, sep, node = selector.partition("::")
            path = (REPO_ROOT / filename).resolve()
            if selector.startswith("-") or REPO_ROOT not in path.parents or not path.is_file():
                parser.error(f"Expected a pytest file or node ID in this checkout, got {selector!r}")
            selectors.extend(["--" + name.replace("_", "-"), f"{path.relative_to(REPO_ROOT)}{sep}{node}"])
    output = args.output_dir.resolve()
    if output == REPO_ROOT or REPO_ROOT in output.parents:
        parser.error("Choose a results directory outside the source checkout")
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"nightly-{stamp}-", dir=output))
    print(f"Nightly results: {run}", flush=True)
    code, reason = 1, ""
    with (run / "run.log").open("w", buffering=1) as log:
        try:
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
            changes = subprocess.check_output(
                ["git", "--no-optional-locks", "status", "--porcelain"], cwd=REPO_ROOT, text=True
            )
            revision = f"{head} (dirty)" if changes else head
            print(
                f"Host {socket.gethostname()} | commit {revision} | profile {args.profile} | selectors {selectors!r}",
                file=log,
            )
            gap = missing_cxx_for_gdn() if args.profile == "gdn" and not args.container else None
            if gap:
                code, reason = 2, f"{gap}. Rerun with --container, or with --profile core"
            else:
                with args.lock.resolve().open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        code, reason = 2, "Device pool lock is in use"
                    else:
                        cards = choose_cards(run, pool, args.devices)
                        if len(cards) < args.devices:
                            code, reason = 2, f"Need {args.devices} idle 910B2s; found {cards}"
                        else:
                            print(f"Selected physical NPUs: {cards}", file=log)
                            with tempfile.TemporaryDirectory(dir=run) as scratch:
                                code = run_suites(args, run, cards, selectors, lock, log, scratch)
        except (OSError, subprocess.SubprocessError) as error:
            code, reason = 1, str(error)
        if reason:
            print(reason, file=log)
    return finish(run, code, reason)


if __name__ == "__main__":
    raise SystemExit(main())
