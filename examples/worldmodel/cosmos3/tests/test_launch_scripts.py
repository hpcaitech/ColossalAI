"""Portable checks for the distributed launch and synchronization scripts."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
COSMOS = REPO / "examples/worldmodel/cosmos3"
SCRIPTS = COSMOS / "scripts"
LAUNCHER = SCRIPTS / "run_6node_train.sh"
SYNC = SCRIPTS / "sync_nodes.sh"
BENCH = SCRIPTS / "bench_online_step_6node.sh"
HARNESS = REPO / "examples/worldmodel/cosmos3_harness/test_ci.sh"


@pytest.mark.parametrize("script", [LAUNCHER, SYNC, BENCH, HARNESS], ids=lambda p: p.name)
def test_shell_syntax(script):
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True, text=True)


def _env(tmp_path):
    # Keep these tests independent of the workstation's cluster configuration.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path)}
    env.update(
        LOCAL=str(tmp_path / "local"),
        CKPT=str(tmp_path / "checkpoint"),
        DATA=str(tmp_path / "dataset"),
        REPO_DIR=str(REPO),
        NODES="node0 node1",
        MASTER="master",
        CONTAINER="training",
        DEST=str(tmp_path / "destination"),
    )
    return env


@pytest.mark.parametrize("missing", ["TAG", "NODES", "MASTER", "LOCAL", "CKPT", "DATA", "CONTAINER"])
def test_launcher_rejects_missing_configuration_before_remote_commands(tmp_path, missing):
    env = _env(tmp_path)
    marker = tmp_path / "remote-called"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "docker"):
        stub = bindir / name
        stub.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 99\n")
        stub.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env["PATH"]
    if missing != "TAG":
        env.pop(missing)
    result = subprocess.run(
        ["bash", str(LAUNCHER)] + ([] if missing == "TAG" else ["tag"]),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("missing", ["DEST", "HOST"])
def test_sync_rejects_missing_configuration_before_remote_commands(tmp_path, missing):
    env = _env(tmp_path)
    marker = tmp_path / "remote-called"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "rsync", "docker"):
        stub = bindir / name
        stub.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 99\n")
        stub.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env["PATH"]
    if missing == "DEST":
        env.pop("DEST")
    result = subprocess.run(
        ["bash", str(SYNC)] + ([] if missing == "HOST" else ["node0"]),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("missing", ["LOCAL", "CKPT", "DATA"])
def test_bench_rejects_missing_required_paths(tmp_path, missing):
    env = _env(tmp_path)
    env.pop(missing)
    result = subprocess.run(
        ["bash", str(BENCH), "tag", "0", "master"], env=env, capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    assert missing in result.stderr


@pytest.mark.parametrize(
    ("overrides", "nproc", "shards", "cache", "interface"),
    [
        ({}, "8", "8", True, None),
        ({"NPROC_PER_NODE": "4", "ACTION_CACHE": "", "HCCL_SOCKET_IFNAME": "eth0"}, "4", "4", False, "eth0"),
        ({"NPROC_PER_NODE": "4", "HSDP_SHARD_SIZE": "2"}, "4", "2", True, None),
    ],
)
def test_bench_passes_launch_arguments_and_environment(tmp_path, overrides, nproc, shards, cache, interface):
    env = _env(tmp_path)
    env.update(overrides)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    capture = tmp_path / "capture.json"
    python = bindir / "python"
    program = (
        "import json, os, sys\n"
        "with open(os.environ['CAPTURE'], 'w') as f:\n"
        "    json.dump({'argv': sys.argv[1:], 'interface': os.environ.get('HCCL_SOCKET_IFNAME')}, f)\n"
    )
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(program)} "$@"\n')
    python.chmod(0o755)
    env.update(VENV_BIN=str(bindir), CAPTURE=str(capture))
    subprocess.run(
        ["bash", str(BENCH), "tag", "0", "master", "--extra-flag"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    captured = json.loads(capture.read_text())
    argv = captured["argv"]
    assert f"--nproc_per_node={nproc}" in argv
    assert argv[argv.index("--hsdp-shard-size") + 1] == shards
    assert ("--action-cache" in argv) is cache
    if cache:
        assert argv[argv.index("--action-cache") + 1] == str(tmp_path / "local/action_cache")
    assert captured["interface"] == interface
    assert "--extra-flag" in argv


def test_no_machine_specific_configuration_in_cosmos_sources():
    # Catch accidental workstation paths, private IPs, and a machine-specific interface.
    patterns = [
        re.compile(r"/(?:Users|home)/[^/\s\"']+"),
        re.compile(r"/mnt/disk\d+/"),
        re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"),
        re.compile(r"\bbond1\b"),
    ]
    problems = []
    for root in (COSMOS, HARNESS.parent):
        for path in root.rglob("*"):
            if (
                "vendor" in path.relative_to(root).parts
                or path == Path(__file__)
                or not path.is_file()
                or path.suffix not in {".py", ".sh", ".md", ".yaml", ".yml", ".json", ".toml"}
            ):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if any(pattern.search(line) for pattern in patterns):
                    problems.append(f"{path.relative_to(REPO)}:{number}: {line.strip()}")
    assert not problems, "\n".join(problems)
