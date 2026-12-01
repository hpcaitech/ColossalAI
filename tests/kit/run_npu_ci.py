"""Run the single-device Ascend smoke or selected repository tests on allocated NPUs.

    python -m tests.kit.run_npu_ci --smoke --profile core --output results/npu-smoke
    python -m tests.kit.run_npu_ci --smoke --profile gdn --output results/npu-gdn
    python -m tests.kit.run_npu_ci --devices 2 --output results/npu-tests -- tests/path.py::test_case

The default core profile runs the BF16 training step. The gdn profile also runs FLA GDN forward/backward.
The gdn smoke requires fla-core==0.6.0 and triton-ascend==3.6.0.
Smoke runs by default when no test selectors are supplied.
Set ASCEND_RT_VISIBLE_DEVICES (or use a container with devices assigned) before invoking this runner.
"""

import argparse
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_PROFILES = {
    "core": ("test_npu_bf16_step", "test_npu_hccl_collective"),
    "gdn": ("test_npu_bf16_step", "test_npu_hccl_collective", "test_npu_fla_gdn"),
}


def missing_cxx_for_gdn():
    """Report why Triton-Ascend cannot start here, or None when a C++ compiler is available.

    The Ascend Triton backend compiles a pybind11 extension while its driver initializes, so the
    gdn profile needs a C++ toolchain. Hosts that only ship gcc fail inside the vendor driver;
    the pinned CI image carries clang++ and the matching headers.
    """
    if os.environ.get("CC") or shutil.which("clang++") or shutil.which("g++"):
        return None
    return "Triton-Ascend builds its runtime extension with clang++, g++ or CC, and this environment has none"


def _require_npus(devices):
    import torch
    import torch_npu

    count = torch.npu.device_count() if torch.npu.is_available() else 0
    if count < devices:
        raise RuntimeError(f"Need {devices} visible Ascend device(s), found {count}")
    return torch, torch_npu, count


def _device_zero():
    torch, _, _ = _require_npus(1)
    torch.npu.set_device(0)
    return torch, torch.device("npu:0")


def _check_gradients(torch, device, **tensors):
    for name, tensor in tensors.items():
        grad = tensor.grad
        assert grad is not None, f"Missing gradient for {name}"
        assert grad.device == device and grad.shape == tensor.shape, f"Incorrect gradient layout for {name}"
        values = grad.detach().float().cpu()
        assert torch.isfinite(values).all() and torch.count_nonzero(values), f"Invalid gradient for {name}"


def test_npu_bf16_step():
    torch, device = _device_zero()
    from colossalai.accelerator import get_accelerator

    accelerator = get_accelerator()
    assert accelerator.name == "npu", f"ColossalAI selected {accelerator.name}"
    assert accelerator.get_current_device() == device
    torch.manual_seed(0)
    layer = torch.nn.Linear(64, 64).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.25, foreach=False)
    inputs = torch.randn(4, 64).to(device=device, dtype=torch.bfloat16).requires_grad_()
    before = layer.weight.detach().cpu()
    output = layer(inputs)
    assert output.device == device and output.dtype == torch.bfloat16
    loss = output.float().square().mean()
    assert torch.isfinite(loss.detach().cpu()), "Non-finite BF16 loss"
    loss.backward()
    _check_gradients(torch, device, inputs=inputs, weight=layer.weight, bias=layer.bias)
    optimizer.step()
    torch.npu.synchronize(device)
    assert not torch.equal(before, layer.weight.detach().cpu()), "BF16 optimizer step did not change weights"


def test_npu_hccl_collective():
    """Build a real HCCL communicator and run one collective through it.

    test_npu_bf16_step never constructs a process group, so an environment that cannot start
    HCCL still passes the smoke and then fails every distributed suite at its first collective.
    That is not hypothetical: a container whose passwd has no entry for the runner's uid gets
    "ra init failed, return[19]" out of hcclGetRootInfo, and a green single-card smoke said
    nothing about it. All three Qwen L1 backbones are distributed, so the smoke has to prove the
    communicator can be built.

    One rank is deliberate. The failure is in building the communicator, not in the exchange
    between ranks, so this catches the class without asking the scheduler for a second board.
    Multi-rank behaviour belongs to the L1 suites.
    """
    import socket

    import torch.distributed as dist

    torch, device = _device_zero()
    assert not dist.is_initialized(), "A previous case left a process group behind"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="hccl", rank=0, world_size=1)
    try:
        tensor = torch.full((8,), 3.0, device=device)
        dist.all_reduce(tensor)
        torch.npu.synchronize(device)
        assert torch.equal(tensor.cpu(), torch.full((8,), 3.0)), "Single-rank HCCL all_reduce altered the tensor"
    finally:
        dist.destroy_process_group()


def test_npu_fla_gdn(record_testsuite_property):
    gap = missing_cxx_for_gdn()
    assert gap is None, gap
    for package, expected in (("fla-core", "0.6.0"), ("triton-ascend", "3.6.0")):
        installed = version(package)
        record_testsuite_property(package, installed)
        assert installed == expected, f"Expected {package}=={expected}, found {installed}"

    torch, device = _device_zero()
    import triton

    # FLA catches target discovery errors and falls back before entering the kernel.
    target = triton.runtime.driver.active.get_current_target()
    record_testsuite_property("triton_backend", target.backend)
    assert target.backend == "npu", f"Expected Triton NPU backend, got {target.backend!r}"

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    generator = torch.Generator().manual_seed(0)
    shape = (1, 64, 2, 64)
    host_q = torch.nn.functional.normalize(torch.randn(shape, generator=generator), dim=-1)
    host_k = torch.nn.functional.normalize(torch.randn(shape, generator=generator), dim=-1)
    q = host_q.to(device=device, dtype=torch.bfloat16).requires_grad_()
    k = host_k.to(device=device, dtype=torch.bfloat16).requires_grad_()
    v = torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16).requires_grad_()
    g = torch.nn.functional.logsigmoid(torch.rand(shape[:-1], generator=generator)).to(device).requires_grad_()
    beta = torch.rand(shape[:-1], generator=generator).sigmoid().to(device, dtype=torch.bfloat16).requires_grad_()
    output, _ = chunk_gated_delta_rule(q, k, v, g, beta)
    assert output.device == device and output.shape == shape and output.dtype == torch.bfloat16
    loss = output.float().square().mean()
    assert torch.isfinite(loss.detach().cpu()), "Non-finite FLA GDN output"
    loss.backward()
    _check_gradients(torch, device, q=q, k=k, v=v, g=g, beta=beta)
    torch.npu.synchronize(device)


def _write_error_report(report, name, error):
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", name="npu-ci", tests="1", errors="1", failures="0", skipped="0")
    case = ET.SubElement(suite, "testcase", classname="npu_ci", name=name)
    ET.SubElement(case, "error", message=str(error)).text = f"{type(error).__name__}: {error}"
    ET.ElementTree(suites).write(report, encoding="utf-8", xml_declaration=True)


def _run(scratch, report, devices, smoke_tests, selectors):
    ascend_cache = scratch / "ascend-cache"
    ascend_runtime = scratch / "ascend-runtime"
    ascend_cache.mkdir()
    ascend_runtime.mkdir()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(scratch),
        TEMP=str(scratch),
        TMP=str(scratch),
        XDG_CACHE_HOME=str(scratch / "cache"),
        TRITON_CACHE_DIR=str(scratch / "triton"),
        TORCH_EXTENSIONS_DIR=str(scratch / "torch-extensions"),
        ASCEND_CACHE_PATH=str(ascend_cache),
        ASCEND_WORK_PATH=str(ascend_runtime),
        ACL_OP_COMPILER_CACHE_DIR=str(ascend_cache),
    )
    sys.dont_write_bytecode = True
    try:
        torch, torch_npu, count = _require_npus(devices)
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        _write_error_report(report, "visible_ascend_devices", error)
        print(f"Ascend preflight failed: {error}", file=sys.stderr)
        return 1
    print(
        f"Ascend preflight: {count} visible device(s), torch={torch.__version__}, torch_npu={torch_npu.__version__}",
        flush=True,
    )

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(scratch / "pytest"),
        "--junitxml",
        str(report),
    ]
    command.extend(f"{Path(__file__).resolve()}::{name}" for name in smoke_tests)
    command.extend(selectors)
    result = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if not report.is_file():
        error = RuntimeError(f"pytest exited with code {result.returncode} without a report")
        _write_error_report(report, "pytest_report", error)
        return result.returncode or 1
    if result.returncode:
        return result.returncode

    try:
        cases = list(ET.parse(report).iter("testcase"))
    except ET.ParseError as error:
        _write_error_report(report, "pytest_report", error)
        return 1
    passed = [case for case in cases if all(case.find(status) is None for status in ("error", "failure", "skipped"))]
    passed_smoke = {
        case.get("name")
        for case in passed
        if case.get("classname", "").rsplit(".", 1)[-1] == "run_npu_ci" and case.get("name") in smoke_tests
    }
    if not set(smoke_tests).issubset(passed_smoke) or (selectors and len(passed) == len(passed_smoke)):
        print("NPU CI failed: a required smoke or the selected pytest suite did not run to completion", file=sys.stderr)
        return 1
    print(f"NPU CI: {len(passed)} passed, {len(cases) - len(passed)} skipped")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Run the smoke profile alongside selected tests")
    parser.add_argument(
        "--profile",
        choices=SMOKE_PROFILES,
        default="core",
        help="Smoke coverage: BF16 (core) or BF16 and FLA GDN (gdn)",
    )
    parser.add_argument("--devices", type=int, default=1, help="Minimum number of visible NPU devices")
    parser.add_argument("--output", type=Path, help="Directory in which to keep junit.xml")
    parser.add_argument("selectors", nargs="*", help="Local pytest paths or node IDs")
    args = parser.parse_args()
    if args.devices < 1:
        parser.error("--devices must be at least 1")
    for selector in args.selectors:
        path = (REPO_ROOT / selector.split("::", 1)[0]).resolve()
        if selector.startswith("-") or not path.is_relative_to(REPO_ROOT) or not path.exists():
            parser.error(f"Expected a repository pytest selector, got {selector!r}")

    smoke_tests = SMOKE_PROFILES[args.profile] if args.smoke or not args.selectors else ()
    scratch_root = REPO_ROOT / "tmp"
    scratch_root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="npu-ci-", dir=scratch_root) as directory:
        scratch = Path(directory)
        report = scratch / "junit.xml"
        result = _run(scratch, report, args.devices, smoke_tests, args.selectors)
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report, args.output / "junit.xml")
        return result


if __name__ == "__main__":
    raise SystemExit(main())
