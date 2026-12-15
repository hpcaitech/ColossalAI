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
