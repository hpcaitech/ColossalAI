"""Validate and install the locked ColossalAI NPU dependency image profile."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit

PROFILE = Path(__file__).resolve().parent
GPU_LOCK = PROFILE.parent / "torch213" / "requirements.lock"
SHARED_LOCK = PROFILE / "requirements-shared.lock"
SOURCES_LOCK = PROFILE / "requirements-sources.lock"
FLA_LOCK = PROFILE / "requirements-fla.lock"
TRITON_LOCK = PROFILE / "requirements-triton.lock"
VISION_LOCK = PROFILE / "requirements-vision.lock"
TORCH_PACKAGES = ("torch", "torch-npu", "torchvision", "torchaudio")
FLA_PINS = {"flash-linear-attention": "0.6.0", "fla-core": "0.6.0"}
VISION_PIN = {"torchvision": "0.28.0+cpu"}
TRITON_VERSION = "3.6.0"
TRITON_WHEEL = f"triton_ascend-{TRITON_VERSION}-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
TRITON_SHA256 = "f10e5b1eedbafe94d058dda15794c94b38af71890f8bfa3cb1223f0437c81043"
HASH_PATTERN = re.compile(
    r"([a-zA-Z0-9._-]+==\S+|(?:torchvision|triton-ascend) @ https://\S+) --hash=sha256:[a-f0-9]{64}"
)
KNOWN_TRITON_CONFLICTS = {
    "triton-ascend 3.6.0 requires triton, which is not installed.",
    "triton-ascend 3.6.0 has requirement attrs==24.2.0, but you have attrs 26.1.0.",
    "triton-ascend 3.6.0 has requirement numpy==1.26.4, but you have numpy 2.2.6.",
    "triton-ascend 3.6.0 has requirement decorator==5.1.1, but you have decorator 5.3.1.",
    "triton-ascend 3.6.0 has requirement psutil==6.0.0, but you have psutil 7.2.2.",
    "triton-ascend 3.6.0 has requirement pytest<9.0.0,>=8.3.2, but you have pytest 7.4.4.",
}


def read_pins(lock, require_hash=True):
    pins = {}
    for number, line in enumerate(lock.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if require_hash:
            match = HASH_PATTERN.fullmatch(line)
            if match is None:
                raise ValueError(f"{lock}:{number}: expected one exact artifact with a SHA-256 hash")
            line = match[1]
        if " @ " in line:
            name, url = line.split(" @ ", 1)
            file = unquote(Path(urlsplit(url).path).name)
            distribution = name.replace("-", "_")
            match = re.fullmatch(rf"{distribution}-([0-9.+a-z]+)-cp312-cp312-[\w.]+_aarch64\.whl", file)
            if match is None:
                raise ValueError(f"{lock}:{number}: expected an ARM64 CPython 3.12 wheel")
            version = match[1]
        else:
            name, version = line.split("==", 1)
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in pins:
            raise ValueError(f"{lock}:{number}: duplicate pin for {name}")
        pins[name] = version
    return pins


def validate_locks():
    """Offline check that shared versions and the backend overlay agree with the profile."""
    gpu = read_pins(GPU_LOCK, require_hash=False)
    expected = {name: version for name, version in gpu.items() if not name.startswith(("cuda-", "nvidia-"))}
    shared = read_pins(SHARED_LOCK)
    sources = read_pins(SOURCES_LOCK)
    fla = read_pins(FLA_LOCK)
    packages = shared | sources
    if shared.keys() & sources.keys() or packages.keys() & fla.keys():
        raise ValueError("Packages must be pinned exactly once across the NPU locks")
    if packages != expected:
        differences = sorted(
            name for name in packages.keys() | expected.keys() if packages.get(name) != expected.get(name)
        )
        raise ValueError(f"GPU and NPU shared lock versions differ for: {', '.join(differences)}")
    if any(fla.get(name) != version for name, version in FLA_PINS.items()):
        raise ValueError(f"The FLA version pins must be {FLA_PINS}")
    if read_pins(VISION_LOCK) != VISION_PIN:
        raise ValueError("The TorchVision fallback pin does not match the NPU profile")
    if read_pins(TRITON_LOCK) != {"triton-ascend": TRITON_VERSION} or (
        f" --hash=sha256:{TRITON_SHA256}\n" not in TRITON_LOCK.read_text(encoding="utf-8")
    ):
        raise ValueError("The Triton-Ascend lock must use the official GDN diagnostic wheel and hash")
    if (packages.keys() | fla.keys()) & {*TORCH_PACKAGES, "triton", "triton-ascend", "flash-attn", "apex"}:
        raise ValueError("The lock must preserve Ascend Torch wheels and omit GPU-only backends")
    if any(name.startswith(("cuda-", "nvidia-")) for name in fla):
        raise ValueError("The FLA lock must omit CUDA-only distributions")
    return packages, fla


def base_runtime():
    return {name: metadata.version(name) for name in TORCH_PACKAGES if installed(name)}


def installed(name):
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def pip(*arguments, check=True, **kwargs):
    return subprocess.run(
        [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", *arguments],
        check=check,
        **kwargs,
    )


def install_gdn(options, wheelhouse):
    wheel = (wheelhouse / TRITON_WHEEL).resolve()
    if wheel.is_file():
        with tempfile.TemporaryDirectory(prefix="npu-gdn-") as directory:
            wheel_lock = Path(directory) / "triton-ascend.lock"
            requirement = f"triton-ascend @ {wheel.as_uri()} --hash=sha256:{TRITON_SHA256}"
            wheel_lock.write_text(requirement + "\n", encoding="utf-8")
            pip(*options, "--only-binary=:all:", "-r", str(wheel_lock), "-r", str(FLA_LOCK))
    else:
        pip(*options, "--only-binary=:all:", "-r", str(TRITON_LOCK), "-r", str(FLA_LOCK))


def check_installed_dependencies(profile, report):
    result = pip("check", check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    report.write_text(result.stdout, encoding="utf-8")
    print(result.stdout, end="", flush=True)
    if result.returncode:
        conflicts = {line for line in result.stdout.splitlines() if line}
        if profile != "gdn" or result.returncode != 1 or conflicts != KNOWN_TRITON_CONFLICTS:
            raise RuntimeError(f"Unexpected pip check result for the {profile} NPU image")
        print("GDN diagnostic profile retains the documented Triton-Ascend metadata conflicts.", flush=True)


def install(packages, fla, index_url, profile, wheelhouse):
    if sys.platform != "linux" or platform.machine() != "aarch64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("The NPU dependency image requires Linux ARM64 and CPython 3.12")
    if sys.prefix == sys.base_prefix or os.environ.get("PYTHONPATH"):
        raise RuntimeError("Install from the training venv after sourcing train-env.sh")
    runtime = base_runtime()
    for name in ("torch", "torch-npu"):
        if not runtime.get(name, "").startswith("2.13."):
            raise RuntimeError(f"Expected {name} 2.13.x from the Ascend base, found {runtime.get(name)}")
    if "torchvision" not in runtime and runtime["torch"].partition("+")[0] != "2.13.0":
        raise RuntimeError("This base needs its matching TorchVision. The CPU fallback requires Torch 2.13.0.")

    options = (
        "install",
        "--index-url",
        index_url,
        "--no-deps",
        "--require-hashes",
        "--no-cache-dir",
        "--force-reinstall",
    )
    pip(*options, "--only-binary=:all:", "-r", str(SHARED_LOCK))
    pip(*options, "--no-binary=:all:", "--no-build-isolation", "-r", str(SOURCES_LOCK))
    if "torchvision" not in runtime:
        pip(*options, "--only-binary=:all:", "-r", str(VISION_LOCK))
    if profile == "gdn":
        install_gdn(options, wheelhouse)
        packages |= fla | {"triton-ascend": TRITON_VERSION}
    elif any(installed(name) for name in (*FLA_PINS, "triton-ascend")):
        raise RuntimeError("The core training environment unexpectedly exposes a GDN backend")

    expected_runtime = runtime if "torchvision" in runtime else runtime | VISION_PIN
    if base_runtime() != expected_runtime:
        raise RuntimeError("Installing NPU dependencies changed the Ascend base Torch packages")
    check_versions(packages)
    for distribution in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        if name.startswith(("cuda-", "nvidia-")) or name in {"triton", "flash-attn", "apex"}:
            raise RuntimeError(f"Unexpected GPU-only distribution in the NPU image: {name}")
    check_installed_dependencies(profile, PROFILE / "pip-check.txt")
    (PROFILE / "npu-profile").write_text(profile + "\n", encoding="utf-8")
    (PROFILE / "npu-runtime.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (PROFILE / "installed-packages.txt").open("w", encoding="utf-8") as inventory:
        subprocess.run(
            [sys.executable, "-m", "pip", "--isolated", "list", "--format=freeze"],
            stdout=inventory,
            check=True,
        )


def check_versions(packages):
    for name, version in packages.items():
        actual = metadata.version(name)
        if actual != version:
            raise RuntimeError(f"Expected {name}=={version}, found {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-lock", action="store_true", help="Validate the source locks without installing")
    checks.add_argument(
        "--check-runtime", type=Path, metavar="REPORT", help="Verify the running environment and save its pip check"
    )
    parser.add_argument("--index-url", default="https://pypi.org/simple")
    parser.add_argument("--profile", choices=("core", "gdn"), default="core")
    parser.add_argument("--fla-wheelhouse", type=Path, default=PROFILE / "wheelhouse")
    args = parser.parse_args()
    packages, fla = validate_locks()
    if args.check_lock:
        print(f"NPU locks validated with {len(packages)} shared pins and {len(fla) + 1} GDN diagnostic pins")
        return
    if args.check_runtime is not None:
        check_installed_dependencies(args.profile, args.check_runtime)
        runtime = json.loads((PROFILE / "npu-runtime.json").read_text(encoding="utf-8"))
        if "torchvision" not in runtime:
            runtime.update(VISION_PIN)
        if args.profile == "gdn":
            packages |= fla | {"triton-ascend": TRITON_VERSION}
        check_versions(packages | runtime)
        return
    install(packages, fla, args.index_url, args.profile, args.fla_wheelhouse)


if __name__ == "__main__":
    main()
