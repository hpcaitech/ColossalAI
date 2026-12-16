#!/usr/bin/env python3
"""Report idle 910B2 capacity for the pull request gate.

The reserved host is shared with other people's training jobs, so the rule this
applies is deliberately the same one the nightly run uses: see
tests/kit/npu_devices.py. This script only reports; the launcher picks the
boards again under the pool lock immediately before it starts a container, so
what a job takes is what was free a moment earlier rather than what was free
when this gate ran.
"""

import argparse
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.kit.npu_devices import card_pool, choose_cards

NO_CAPACITY = 2


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def append_outputs(path, values):
    if path is None:
        return
    with path.open("a", encoding="utf-8") as output:
        for key, value in values.items():
            if isinstance(value, bool):
                value = str(value).lower()
            output.write(f"{key}={value}\n")


def append_summary(path, result):
    if path is None:
        return
    with path.open("a", encoding="utf-8") as summary:
        summary.write("## Ascend 910B capacity gate\n\n")
        summary.write(f"- Host: `{result['host']}`\n")
        summary.write(f"- Runner: `{result['runner']}`\n")
        summary.write(f"- Boards required: `{result['required']}`\n")
        summary.write(f"- Idle board indices: `{result['idle_npu_indices']}`\n")
        summary.write(f"- Ready: `{str(result['ready']).lower()}`\n")
        if not result["ready"]:
            summary.write(
                "\nThe run was skipped because another job on this host is using the "
                "boards. This is not a failure of the pull request.\n"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, default=1, help="Number of simultaneously idle boards required")
    parser.add_argument(
        "--pool",
        default=os.environ.get("COLOSSAL_NPU_POOL") or "auto",
        help="Boards CI is allowed to use at all, or auto for every board on the host",
    )
    parser.add_argument("--lock", type=Path, default=os.environ.get("COLOSSAL_NPU_LOCK"))
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="The caller already holds the pool lock; taking it again would deadlock",
    )
    parser.add_argument("--print-devices", action="store_true", help="Print only the chosen indices, for the launcher")
    parser.add_argument("--github-output", type=Path, default=os.environ.get("GITHUB_OUTPUT"))
    parser.add_argument("--summary", type=Path, default=os.environ.get("GITHUB_STEP_SUMMARY"))
    args = parser.parse_args(argv)

    if args.devices < 1:
        parser.error("--devices must be at least 1")
    if not args.no_lock and args.lock is None:
        parser.error("Set COLOSSAL_NPU_LOCK or pass --lock, or pass --no-lock when the caller holds it")

    import fcntl

    result = {
        "host": socket.gethostname().split(".")[0],
        "runner": os.environ.get("RUNNER_NAME"),
        "checked_at": utcnow(),
        "required": args.devices,
    }
    try:
        pool = card_pool(args.pool)
        if args.no_lock:
            cards = choose_cards(None, pool, args.devices)
        else:
            args.lock.parent.mkdir(parents=True, exist_ok=True)
            with args.lock.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                cards = choose_cards(None, pool, args.devices)
        result["idle_npu_indices"] = cards
        result["idle_npu_count"] = len(cards)
        result["ready"] = len(cards) >= args.devices
        result["devices"] = ",".join(str(card) for card in cards)
        append_outputs(
            args.github_output,
            {"idle_npu_count": len(cards), "ready": result["ready"], "devices": result["devices"]},
        )
        append_summary(args.summary, result)
    except (OSError, RuntimeError, ValueError) as error:
        result["error"] = str(error)
        print(json.dumps(result, indent=2), flush=True)
        return 1

    if args.print_devices:
        if not result["ready"]:
            print(f"Need {args.devices} idle 910B2s; found {cards}", file=sys.stderr)
            return NO_CAPACITY
        print(result["devices"])
        return 0

    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["ready"] else NO_CAPACITY


if __name__ == "__main__":
    sys.exit(main())
