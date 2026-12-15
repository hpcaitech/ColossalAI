"""Check whether this node holds the files needed to resume a checkpoint.

Use --local-ranks to specify all global ranks on this node, for example 0-7,16.
For an unpublished .incomplete-* directory, --manifest can point to rank 0's
checkpoint-*/complete.json. Missing shared files may be fetched from rank 0;
rank-local files cannot. Exit 0 means the local files passed the selected checks,
1 means a check failed, and 2 means there is insufficient evidence to decide.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

RANK_FILE_PREFIXES = ("rng-", "master-", "ema-")


def is_rank_file(name: str) -> bool:
    return name.startswith(RANK_FILE_PREFIXES)


def rank_of(name: str) -> int | None:
    match = re.fullmatch(r"(?:rng|master|ema)-(\d+)\.pt", name)
    return int(match.group(1)) if match else None


def parse_ranks(value: str) -> set[int]:
    ranks: set[int] = set()
    for part in value.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if not match:
            raise argparse.ArgumentTypeError("ranks must be comma-separated numbers or inclusive ranges")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if end < start:
            raise argparse.ArgumentTypeError("rank ranges must be ascending")
        ranks.update(range(start, end + 1))
    return ranks


def published_generation(root: Path) -> Path | None:
    latest = root / "latest.json"
    if latest.is_file():
        return root / json.loads(latest.read_text())["generation"]
    generations = sorted(p for p in root.glob("checkpoint-*") if (p / "complete.json").is_file())
    return generations[-1] if generations else None


def newest_staging(root: Path) -> Path | None:
    staging = sorted(p for p in root.glob(".incomplete-*") if p.is_dir())
    return staging[-1] if staging else None


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="run directory containing checkpoints/")
    parser.add_argument("--world", type=int, default=48, help="checkpoint world size")
    parser.add_argument("--local-ranks", type=parse_ranks, help="all global ranks on this node, e.g. 0-7,16")
    parser.add_argument("--manifest", type=Path, help="rank 0's checkpoint-*/complete.json")
    parser.add_argument("--no-hash", action="store_true", help="check presence only; skip all SHA256 checks")
    args = parser.parse_args()
    if args.world <= 0:
        parser.error("--world must be positive")
    if args.local_ranks is not None and any(rank >= args.world for rank in args.local_ranks):
        parser.error("--local-ranks must be within 0..world-1")

    root = args.run_dir / "checkpoints"
    try:
        generation = published_generation(root)
        staging = newest_staging(root)
        manifest_path = args.manifest or (generation / "complete.json" if generation else None)
        if manifest_path is None:
            if staging is None:
                print(f"[ckpt] FAIL no checkpoint generation or staging directory under {root}")
                return 1
            held_rank_files = [p.name for p in staging.iterdir() if p.is_file() and rank_of(p.name) is not None]
            if not held_rank_files:
                print(f"[ckpt] FAIL staging {staging.name} has no rank-local files")
                return 1
            if args.local_ranks is not None:
                missing_rng = [
                    f"rng-{rank:05d}.pt"
                    for rank in sorted(args.local_ranks)
                    if not (staging / f"rng-{rank:05d}.pt").is_file()
                ]
                if missing_rng:
                    print(f"[ckpt] FAIL missing rank-local RNG: {', '.join(missing_rng)}")
                    return 1
            print(f"[ckpt] UNVERIFIED staging {staging.name}: supply rank 0's manifest with --manifest")
            return 2
        manifest = json.loads(manifest_path.read_text())
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("manifest has no file table")
        declared = manifest.get("generation")
        parent_name = manifest_path.parent.name
        parent_generation = parent_name if parent_name.startswith("checkpoint-") else None
        if declared and parent_generation and declared != parent_generation:
            raise ValueError("manifest generation differs from its checkpoint directory")
        manifest_generation = declared or parent_generation
        if (
            not isinstance(manifest_generation, str)
            or not manifest_generation.startswith("checkpoint-")
            or Path(manifest_generation).name != manifest_generation
        ):
            print("[ckpt] INCONCLUSIVE cannot determine manifest generation from its contents or directory")
            return 2
        expected_generation = root / manifest_generation
        expected_staging = root / (".incomplete-" + manifest_generation[len("checkpoint-") :])
        if expected_generation.is_dir():
            directory = expected_generation
        elif expected_staging.is_dir():
            directory = expected_staging
        elif staging is not None:
            raise ValueError(f"staging {staging.name} does not match manifest generation {manifest_generation}")
        else:
            raise ValueError(f"no local directory for manifest generation {manifest_generation}")
        if manifest.get("world_size") is not None and manifest["world_size"] != args.world:
            raise ValueError(f"manifest world size {manifest['world_size']} differs from --world {args.world}")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"[ckpt] FAIL {exc}")
        return 1

    print(f"[ckpt] generation {manifest_generation}; checking {directory.name}")
    if args.no_hash:
        print("[ckpt] WARNING --no-hash: SHA256 checks are skipped for all files")
    problems: list[str] = []
    for prefix in ("model/", "optimizer/"):
        if not any(name.startswith(prefix) for name in files):
            problems.append(f"manifest has no {prefix} files")
    if "training_state.pt" not in files:
        problems.append("manifest has no training_state.pt")
    if any(is_rank_file(name) and rank_of(name) is None for name in files):
        problems.append("manifest contains an invalid rank-local filename")

    rank_names = [name for name in files if is_rank_file(name) and rank_of(name) is not None]
    observed_names = [p.name for p in directory.iterdir() if p.is_file() and is_rank_file(p.name)]
    unlisted = sorted(name for name in observed_names if name not in files)
    if unlisted:
        problems.append(f"rank-local file(s) absent from manifest: {', '.join(unlisted)}")
    observed_ranks = {rank_of(name) for name in observed_names if rank_of(name) is not None}
    ranks = args.local_ranks
    if ranks is None:
        if args.world == 1:
            ranks = {0}
        elif all((directory / f"rng-{rank:05d}.pt").is_file() for rank in range(args.world)):
            ranks = set(range(args.world))
    if ranks is not None:
        print(f"[ckpt] local ranks: {sorted(ranks)}")
        for rank in sorted(ranks):
            name = f"rng-{rank:05d}.pt"
            if name not in files:
                problems.append(f"manifest has no RNG for rank {rank} ({name})")
        selected = [name for name in rank_names if rank_of(name) in ranks]
    else:
        # Observed ranks may have missing files; validate their whole manifest entries.
        selected = [name for name in rank_names if rank_of(name) in observed_ranks]
        for rank in sorted(observed_ranks):
            name = f"rng-{rank:05d}.pt"
            if name not in files:
                problems.append(f"manifest has no RNG for observed rank {rank} ({name})")

    missing_local = [name for name in selected if not (directory / name).is_file()]
    if missing_local:
        problems.append(f"missing rank-local file(s): {', '.join(missing_local)}")
    shared = [name for name in files if not is_rank_file(name)]
    absent = [name for name in shared if not (directory / name).is_file()]
    if absent:
        print(f"[ckpt] missing {len(absent)} shared file(s), e.g. {absent[:3]}; resume must fetch them from rank 0")
    if not args.no_hash:
        bad = []
        for name in shared + selected:
            path = directory / name
            if path.is_file() and checksum(path) != files[name]:
                bad.append(name)
        if bad:
            problems.append(f"{len(bad)} file(s) fail their checksum: {', '.join(bad)}")
    if problems:
        for problem in problems:
            print(f"[ckpt] FAIL {problem}")
        return 1
    if ranks is None:
        print("[ckpt] INCONCLUSIVE local rank ownership is unknown; specify --local-ranks")
        return 2
    if args.no_hash:
        print("[ckpt] RESUME-SAFE by presence only; UNVERIFIED checksums (--no-hash)")
    elif absent:
        print("[ckpt] RESUME-SAFE locally if rank 0 can provide the missing shared files")
    else:
        print("[ckpt] RESUME-SAFE on this node: required files passed SHA256 checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
