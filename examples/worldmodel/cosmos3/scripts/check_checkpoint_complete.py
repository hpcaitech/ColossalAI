"""Is this node's copy of a run's checkpoint resumable?  Reads one node's run directory and says why not.

``save_checkpoint`` writes the model, optimizer and public training state on rank zero's node, and each
rank's ``rng-<rank>.pt`` / ``master-<rank>.pt`` on the node that rank runs on.  With ``--out`` on a shared
filesystem every node sees one complete generation.  With ``--out`` on each node's local disk, rank zero's
node publishes ``checkpoint-<id>`` (with ``complete.json`` and ``latest.json``) while the other nodes keep
only their own rank files in ``.incomplete-<id>``.

``--resume`` handles both: it reads the generation name and manifest from rank zero, every rank reports
whether its node is complete, and a node that lacks the shared files receives them over the training
interconnect before validation.  This script applies the same rules from one node's point of view:

    python scripts/check_checkpoint_complete.py /mnt/disk0/<user>/nzf/bench_online/runs/<tag> --world 48

Exit status is 0 when this node can take part in a resume (either it already holds the generation, or it
holds the rank files it wrote and rank zero's node can serve the rest).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Must match cosmos3_harness/checkpoint.py::_RANK_FILE_PREFIXES, which is ("rng-", "master-", "ema-").
# "ema-" was missing here, so this script classified ema-<rank>.pt as a shared file that rank zero's node
# could serve on resume. It cannot: that node holds only its own ranks' copies, and train_sft.py loads
# ema-<rank>.pt per rank, so it is rank-local like the other two. The effect was a generation reported
# RESUME-SAFE when the EMA shadows of the other nodes' ranks were not anywhere.
RANK_FILE_PREFIXES = ("rng-", "master-", "ema-")


def is_rank_file(name: str) -> bool:
    return name.startswith(RANK_FILE_PREFIXES)


def rank_of(name: str) -> int | None:
    stem = Path(name).name
    _, _, suffix = stem.partition("-")
    try:
        return int(suffix.split(".")[0])
    except (TypeError, ValueError):
        return None


def published_generation(root: Path) -> Path | None:
    latest = root / "latest.json"
    if latest.is_file():
        return root / json.loads(latest.read_text())["generation"]
    generations = sorted(p for p in root.glob("checkpoint-*") if (p / "complete.json").is_file())
    return generations[-1] if generations else None


def newest_staging(root: Path) -> Path | None:
    staging = sorted(p for p in root.glob(".incomplete-*") if p.is_dir())
    return staging[-1] if staging else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="the run directory that holds metrics/ and checkpoints/")
    parser.add_argument("--world", type=int, default=48, help="world size the checkpoint must cover")
    parser.add_argument("--no-hash", action="store_true", help="skip the SHA256 pass over the shared files")
    args = parser.parse_args()

    root = args.run_dir / "checkpoints"
    generation = published_generation(root)
    if generation is None:
        staging = newest_staging(root)
        if staging is None:
            print(f"[ckpt] FAIL no checkpoint generation or staging directory under {root}")
            return 1
        held = sorted(p.name for p in staging.iterdir() if p.is_file())
        ranks = sorted({rank_of(name) for name in held if is_rank_file(name)} - {None})
        print(f"[ckpt] this node never published; newest staging is {staging.name}")
        print(f"[ckpt] it holds {len(ranks)} rank file(s): {ranks[:8]}{' ...' if len(ranks) > 8 else ''}")
        print(
            "[ckpt] RESUME-SAFE from this node: --resume fetches model/optimizer/training_state from "
            "rank 0's node and keeps these rank files"
        )
        return 0

    print(f"[ckpt] generation {generation.name}")
    complete = generation / "complete.json"
    if not complete.is_file():
        print("[ckpt] FAIL no complete.json next to this generation")
        return 1
    manifest = json.loads(complete.read_text())
    files = manifest.get("files") or {}
    manifest.get("sizes") or {}
    print(f"[ckpt] manifest lists {len(files)} files, {manifest.get('total_bytes', 0) / 2**30:.1f} GiB")

    problems: list[str] = []
    for prefix in ("model/", "optimizer/"):
        if not any(name.startswith(prefix) for name in files):
            problems.append(f"manifest has no {prefix} files")
    if "training_state.pt" not in files:
        problems.append("manifest has no training_state.pt")

    missing_rank_entries = [rank for rank in range(args.world) if f"rng-{rank:05d}.pt" not in files]
    if missing_rank_entries:
        shown = ", ".join(str(rank) for rank in missing_rank_entries[:6])
        print(
            f"[ckpt] WARN the manifest records no RNG for {len(missing_rank_entries)} of {args.world} ranks "
            f"({shown}{' ...' if len(missing_rank_entries) > 6 else ''}): this generation predates the "
            "per-rank digest gather, so only a shared filesystem can resume it"
        )

    on_disk = {path.name for path in generation.iterdir()} if generation.is_dir() else set()
    held = sorted(name for name in on_disk if is_rank_file(name))
    print(f"[ckpt] this node holds {len(held)} rank file(s): {', '.join(held[:6])}{' ...' if len(held) > 6 else ''}")

    shared = [name for name in files if not is_rank_file(name)]
    absent = [name for name in shared if not (generation / name).is_file()]
    if absent:
        print(f"[ckpt] this node is missing {len(absent)} of {len(shared)} shared files, e.g. {absent[:3]}")
    # The rank files are this node's own copies, so they are checked whether or not the shared shards are
    # here. Under a node-local --out every node except rank zero's is *expected* to be missing those, so
    # gating this on their presence skipped the check on exactly the nodes that hold the only copy of their
    # ranks' RNG, master weights and EMA shadow -- five of the six on this cluster.
    #
    # A rank this node holds any file for is a rank it is responsible for, so every rank-local entry the
    # manifest has for that rank has to be present: a deleted ema-<rank>.pt is in neither ``shared`` nor
    # ``held``, so it was reported as nothing at all, while --resume stops on it.
    held_ranks = {rank_of(name) for name in held} - {None}
    owned = sorted(name for name in files if is_rank_file(name) and rank_of(name) in held_ranks)
    missing_owned = [name for name in owned if not (generation / name).is_file()]
    if missing_owned:
        problems.append(
            f"{len(missing_owned)} rank file(s) for the rank(s) this node holds are missing, "
            f"e.g. {missing_owned[:3]}"
        )
    unknown = [name for name in held if name not in files]
    if unknown:
        problems.append(f"{len(unknown)} rank file(s) are not in the manifest, e.g. {unknown[:3]}")

    if not args.no_hash:
        import hashlib

        # Shared shards only when they are all here; a node that will fetch them has nothing to verify yet.
        to_check = [name for name in owned if name not in missing_owned]
        if not absent:
            to_check = shared + to_check
        bad = []
        for name in to_check:
            path = generation / name
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != files[name]:
                bad.append(name)
        if bad:
            problems.append(f"{len(bad)} file(s) fail their checksum, e.g. {bad[:3]}")

    if problems:
        for problem in problems:
            print(f"[ckpt] FAIL {problem}")
        return 1
    if absent:
        print("[ckpt] RESUME-SAFE from this node: --resume fetches the shared files from rank 0's node")
    else:
        print("[ckpt] RESUME-SAFE on this node: the generation is complete here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
