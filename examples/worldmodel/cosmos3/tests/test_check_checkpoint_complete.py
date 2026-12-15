"""The completeness script must agree with what a real resume verifies."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_checkpoint_complete.py"

PAYLOAD = {
    "training_state.pt": b"state",
    "model/shard.safetensors": b"model",
    "optimizer/shard.safetensors": b"optim",
    "rng-00000.pt": b"rng",
    "master-00000.pt": b"master",
    "ema-00000.pt": b"ema",
}


def build_generation(root: Path, corrupt: str | None = None) -> Path:
    """A single-rank generation whose manifest covers every file, optionally with one file rewritten."""
    generation = root / "checkpoints" / "checkpoint-deadbeef"
    generation.mkdir(parents=True)
    files = {}
    for name, data in PAYLOAD.items():
        path = generation / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
    if corrupt is not None:
        (generation / corrupt).write_bytes(PAYLOAD[corrupt] + b"-corrupt")
    (generation / "complete.json").write_text(json.dumps({"generation": generation.name, "files": files}))
    (root / "checkpoints" / "latest.json").write_text(json.dumps({"generation": generation.name}))
    return root


def run(root: Path):
    return subprocess.run([sys.executable, str(SCRIPT), str(root), "--world", "1"], capture_output=True, text=True)


def test_a_complete_generation_is_resume_safe(tmp_path):
    result = run(build_generation(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESUME-SAFE" in result.stdout


def test_a_corrupted_rank_file_this_node_holds_is_reported(tmp_path):
    """``ema-`` is rank-local, which is what a resume needs, but it still has to be verified here.

    Classifying it as rank-local took it out of the shared set, and for a while nothing else in this
    script looked at it: a single corrupted local ``ema-00000.pt`` reported RESUME-SAFE while the real
    resume still failed on its digest.
    """
    for name in ("ema-00000.pt", "rng-00000.pt", "master-00000.pt"):
        root = build_generation(tmp_path / name.replace(".", "_"), corrupt=name)
        result = run(root)
        assert result.returncode == 1, f"{name}: {result.stdout}"
        assert "fail their checksum" in result.stdout, f"{name}: {result.stdout}"
        assert name in result.stdout


def test_a_corrupted_shared_shard_is_still_reported(tmp_path):
    result = run(build_generation(tmp_path, corrupt="model/shard.safetensors"))
    assert result.returncode == 1
    assert "fail their checksum" in result.stdout


def run_with(root: Path, *args: str, world: int = 2):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), "--world", str(world), *args],
        capture_output=True,
        text=True,
    )


def build_multi(root: Path, ranks=2):
    build_generation(root)
    generation = root / "checkpoints" / "checkpoint-deadbeef"
    manifest_path = generation / "complete.json"
    manifest = json.loads(manifest_path.read_text())
    for rank in range(1, ranks):
        for prefix in ("rng", "master", "ema"):
            name = f"{prefix}-{rank:05d}.pt"
            data = f"{prefix}-{rank}".encode()
            (generation / name).write_bytes(data)
            manifest["files"][name] = hashlib.sha256(data).hexdigest()
    manifest["world_size"] = ranks
    manifest_path.write_text(json.dumps(manifest))
    return generation


def test_missing_local_file_and_entire_rank_fail(tmp_path):
    generation = build_multi(tmp_path)
    (generation / "master-00001.pt").unlink()
    result = run_with(tmp_path, "--local-ranks", "0-1")
    assert result.returncode == 1
    assert "master-00001.pt" in result.stdout
    (generation / "rng-00001.pt").unlink()
    (generation / "ema-00001.pt").unlink()
    result = run_with(tmp_path, "--local-ranks", "0,1")
    assert result.returncode == 1
    assert "rng-00001.pt" in result.stdout
    assert "ema-00001.pt" in result.stdout


def test_manifest_missing_rng_for_owned_rank_fails(tmp_path):
    generation = build_multi(tmp_path)
    manifest_path = generation / "complete.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["files"]["rng-00001.pt"]
    manifest_path.write_text(json.dumps(manifest))
    result = run_with(tmp_path, "--local-ranks", "0-1")
    assert result.returncode == 1
    assert "no RNG for rank 1" in result.stdout


def test_local_rank_is_safe_when_shared_files_are_missing(tmp_path):
    generation = build_multi(tmp_path)
    (generation / "model/shard.safetensors").unlink()
    (generation / "optimizer/shard.safetensors").unlink()
    result = run_with(tmp_path, "--local-ranks", "1")
    assert result.returncode == 0, result.stdout
    assert "RESUME-SAFE locally if rank 0 can provide the missing shared files" in result.stdout


def test_corrupt_ema_detected_even_with_missing_shared_files(tmp_path):
    generation = build_multi(tmp_path)
    (generation / "model/shard.safetensors").unlink()
    (generation / "ema-00001.pt").write_bytes(b"corrupt")
    result = run_with(tmp_path, "--local-ranks", "1")
    assert result.returncode == 1
    assert "missing 1 shared" in result.stdout
    assert "ema-00001.pt" in result.stdout
    assert "fail their checksum" in result.stdout


def test_unknown_ownership_is_inconclusive_not_safe(tmp_path):
    generation = build_multi(tmp_path)
    for prefix in ("rng", "master", "ema"):
        (generation / f"{prefix}-00001.pt").unlink()
    result = run_with(tmp_path)
    assert result.returncode == 2
    assert "INCONCLUSIVE" in result.stdout
    assert "RESUME-SAFE" not in result.stdout


def test_complete_shared_copy_can_infer_all_ranks(tmp_path):
    build_multi(tmp_path)
    result = run_with(tmp_path)
    assert result.returncode == 0, result.stdout
    assert "local ranks: [0, 1]" in result.stdout


def stage_on_other_node(tmp_path):
    source = build_multi(tmp_path / "source")
    target = tmp_path / "target"
    staging = target / "checkpoints" / ".incomplete-deadbeef"
    staging.mkdir(parents=True)
    for prefix in ("rng", "master", "ema"):
        name = f"{prefix}-00001.pt"
        (staging / name).write_bytes((source / name).read_bytes())
    return target, staging, source / "complete.json"


def test_staging_without_manifest_is_unverified(tmp_path):
    target, _, _ = stage_on_other_node(tmp_path)
    result = run_with(target, "--local-ranks", "1")
    assert result.returncode == 2
    assert "UNVERIFIED" in result.stdout
    assert "RESUME-SAFE" not in result.stdout


def test_staging_with_rank_zero_manifest_checks_local_files(tmp_path):
    target, staging, manifest = stage_on_other_node(tmp_path)
    result = run_with(target, "--local-ranks", "1", "--manifest", str(manifest))
    assert result.returncode == 0, result.stdout
    assert "fetch" in result.stdout
    (staging / "ema-00001.pt").write_bytes(b"bad")
    result = run_with(target, "--local-ranks", "1", "--manifest", str(manifest))
    assert result.returncode == 1
    assert "ema-00001.pt" in result.stdout
    (staging / "ema-00001.pt").unlink()
    result = run_with(target, "--local-ranks", "1", "--manifest", str(manifest))
    assert result.returncode == 1
    assert "missing rank-local" in result.stdout


def test_staging_generation_must_match_manifest(tmp_path):
    target, staging, manifest = stage_on_other_node(tmp_path)
    staging.rename(staging.with_name(".incomplete-other"))
    result = run_with(target, "--local-ranks", "1", "--manifest", str(manifest))
    assert result.returncode == 1
    assert "does not match" in result.stdout


def test_staging_requires_known_rank_ownership(tmp_path):
    target, _, manifest = stage_on_other_node(tmp_path)
    result = run_with(target, "--manifest", str(manifest))
    assert result.returncode == 2
    assert "INCONCLUSIVE" in result.stdout


def test_no_hash_explicitly_reports_unverified_checksums(tmp_path):
    generation = build_multi(tmp_path)
    (generation / "ema-00001.pt").write_bytes(b"bad")
    result = run_with(tmp_path, "--local-ranks", "1", "--no-hash")
    assert result.returncode == 0
    assert "UNVERIFIED checksums" in result.stdout
    assert "SHA256 checks are skipped" in result.stdout


def test_rank_range_and_world_validation(tmp_path):
    build_multi(tmp_path)
    for ranks in ("1-0", "0,2", "-1", "0,,1"):
        result = run_with(tmp_path, "--local-ranks", ranks)
        assert result.returncode == 2
        assert "error:" in result.stderr


def test_unlisted_rank_local_file_fails(tmp_path):
    generation = build_multi(tmp_path)
    (generation / "ema-00007.pt").write_bytes(b"unlisted")
    result = run_with(tmp_path, "--local-ranks", "0-1")
    assert result.returncode == 1
    assert "absent from manifest" in result.stdout
    assert "ema-00007.pt" in result.stdout


def test_observed_rank_missing_ema_fails_without_ownership(tmp_path):
    generation = build_multi(tmp_path, ranks=3)
    for prefix in ("rng", "master", "ema"):
        (generation / f"{prefix}-00002.pt").unlink()
    (generation / "ema-00001.pt").unlink()
    result = run_with(tmp_path, world=3)
    assert result.returncode == 1
    assert "missing rank-local" in result.stdout
    assert "ema-00001.pt" in result.stdout


def test_unverified_staging_requires_rank_files_and_owned_rng(tmp_path):
    target = tmp_path / "target"
    staging = target / "checkpoints" / ".incomplete-deadbeef"
    staging.mkdir(parents=True)
    result = run_with(target)
    assert result.returncode == 1
    assert "no rank-local files" in result.stdout
    (staging / "ema-00001.pt").write_bytes(b"ema")
    result = run_with(target, "--local-ranks", "1")
    assert result.returncode == 1
    assert "rng-00001.pt" in result.stdout
    (staging / "rng-00001.pt").write_bytes(b"rng")
    result = run_with(target, "--local-ranks", "1")
    assert result.returncode == 2
    assert "UNVERIFIED" in result.stdout


def test_staging_rejects_corrupt_owned_rng_and_master(tmp_path):
    for prefix in ("rng", "master"):
        target, staging, manifest = stage_on_other_node(tmp_path / prefix)
        name = f"{prefix}-00001.pt"
        (staging / name).write_bytes(b"corrupt")
        result = run_with(target, "--local-ranks", "1", "--manifest", str(manifest))
        assert result.returncode == 1, result.stdout + result.stderr
        assert "fail their checksum" in result.stdout
        assert name in result.stdout
        assert "RESUME-SAFE" not in result.stdout


def test_truncated_metadata_fails_cleanly(tmp_path):
    for metadata in ("latest.json", "complete.json"):
        root = tmp_path / metadata
        generation = build_multi(root)
        path = root / "checkpoints" / metadata if metadata == "latest.json" else generation / metadata
        path.write_text('{"generation":')
        result = run_with(root, "--local-ranks", "0-1")
        assert result.returncode == 1, result.stdout + result.stderr
        assert "[ckpt] FAIL" in result.stdout
        assert "Traceback" not in result.stderr
        assert "RESUME-SAFE" not in result.stdout


def test_manifest_world_mismatch_fails_cleanly(tmp_path):
    build_multi(tmp_path)
    result = run_with(tmp_path, "--local-ranks", "0-1", world=3)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "manifest world size 2 differs from --world 3" in result.stdout
    assert "Traceback" not in result.stderr
    assert "RESUME-SAFE" not in result.stdout
