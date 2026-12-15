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


def build_generation(
    root: Path, corrupt: str | None = None, delete: str | None = None, without_shared: bool = False
) -> Path:
    """A single-rank generation whose manifest covers every file.

    ``without_shared`` leaves the shared shards off disk while keeping them in the manifest, which is what a
    node other than rank zero's looks like under a node-local ``--out``: it holds only its own ranks' files
    and fetches the rest on resume.
    """
    generation = root / "checkpoints" / "checkpoint-deadbeef"
    generation.mkdir(parents=True)
    files = {name: hashlib.sha256(data).hexdigest() for name, data in PAYLOAD.items()}
    for name, data in PAYLOAD.items():
        if without_shared and not name.startswith(("rng-", "master-", "ema-", "training_state")):
            continue
        path = generation / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if corrupt is not None:
        (generation / corrupt).write_bytes(PAYLOAD[corrupt] + b"-corrupt")
    if delete is not None:
        (generation / delete).unlink()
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


def test_a_node_without_the_shared_shards_still_verifies_its_own_rank_files(tmp_path):
    """Five of the six nodes look like this, so gating the rank-file check on the shared shards skipped it.

    Under a node-local ``--out`` only rank zero's node holds the model and optimizer shards; every other node
    holds its own ranks' files and fetches the rest on resume. The check reported RESUME-SAFE on those nodes
    whatever state their only copy of the EMA shadow was in.
    """
    root = build_generation(tmp_path, corrupt="ema-00000.pt", without_shared=True)
    result = run(root)
    assert result.returncode == 1, result.stdout
    assert "fail their checksum" in result.stdout
    assert "ema-00000.pt" in result.stdout


def test_a_missing_file_for_a_rank_this_node_holds_is_reported(tmp_path):
    """A deleted rank file is in neither the shared set nor what the directory listing shows.

    The node plainly owns rank 0 -- its RNG and master weights are here -- so every rank-local entry the
    manifest has for rank 0 has to be here too. A resume stops on the missing one.
    """
    for name in ("ema-00000.pt", "master-00000.pt", "rng-00000.pt"):
        result = run(build_generation(tmp_path / name.replace(".", "_"), delete=name))
        assert result.returncode == 1, f"{name}: {result.stdout}"
        assert "are missing" in result.stdout, f"{name}: {result.stdout}"
        assert name in result.stdout


def test_a_node_without_the_shared_shards_is_resume_safe_when_its_own_files_are_good(tmp_path):
    """The fetch-from-rank-zero path still has to pass, or the check is useless on five nodes out of six."""
    result = run(build_generation(tmp_path, without_shared=True))
    assert result.returncode == 0, result.stdout
    assert "RESUME-SAFE from this node" in result.stdout
