"""Native CUDA/NCCL preparation, not shared-objective/plugin L2 acceptance.

The objective remains the independent test-only official formula. FP32 DP
allows roundoff from collective versus serial reduction (fixed below before
running); same-rank uninterrupted/resumed training must be bitwise identical.
"""

import contextlib
import copy
import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from examples.language.diffusiongemma.training import DiffusionGemmaTrainingModel, freeze_non_text, parameter_aliases
from tests.test_diffusiongemma.reference import (
    official_per_example_loss,
    replay_batch,
    tiny_diffusiongemma,
    training_batch,
)

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs and NCCL")

GRAD_RTOL, GRAD_ATOL = 2e-5, 2e-7
PARAM_RTOL, PARAM_ATOL = 2e-5, 1e-7


def _build(device):
    torch.manual_seed(17)
    backbone = tiny_diffusiongemma()
    freeze_non_text(backbone)
    return DiffusionGemmaTrainingModel(backbone, official_per_example_loss).to(device)


def _configure(rank):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def _port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _connect(rank, port):
    _configure(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=180),
        device_id=torch.device("cuda", rank),
    )


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return copy.deepcopy(value)


def _assert_exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            _assert_exact(actual[name], expected[name])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for candidate, reference in zip(actual, expected):
            _assert_exact(candidate, reference)
    else:
        assert actual == expected


def _gradients(model):
    gradients = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None, name
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        gradients[name] = parameter.grad.detach().cpu().clone()
    assert gradients
    return gradients


def _unequal_batch(device):
    batch = training_batch()
    batch["canvas_mask"][1, 2:] = False
    assert batch["canvas_mask"].sum(-1).tolist() == [4, 2]
    assert batch["encoder_target_mask"].sum(-1).tolist() == [9, 7]
    return {name: value.to(device) for name, value in batch.items()}


def _dp_worker(rank, port, results):
    _connect(rank, port)
    try:
        device = torch.device("cuda", rank)
        model = DistributedDataParallel(_build(device), device_ids=[rank])
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        batch = {name: value[rank : rank + 1] for name, value in _unequal_batch(device).items()}
        output = model(**batch)
        assert torch.isfinite(output["loss"])
        output["loss"].backward()
        gradients = _gradients(model.module)
        optimizer.step()
        torch.save(
            dict(model=_cpu_state(model.module.state_dict()), gradients=gradients),
            f"{results}/dp-rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_two_process_nccl_matches_single_gpu_accumulation(tmp_path):
    _configure(0)
    reference = _build(torch.device("cuda", 0))
    optimizer = torch.optim.SGD(reference.parameters(), lr=1e-2)
    batch = _unequal_batch(torch.device("cuda", 0))
    for row in range(2):
        microbatch = {name: value[row : row + 1] for name, value in batch.items()}
        (reference(**microbatch)["loss"] / 2).backward()
    expected_gradients = _gradients(reference)
    optimizer.step()
    expected_parameters = _cpu_state(reference.state_dict())
    del reference, optimizer, batch
    torch.cuda.empty_cache()
    mp.spawn(_dp_worker, args=(_port(), str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        actual = torch.load(tmp_path / f"dp-rank{rank}.pt", weights_only=True)
        assert actual["gradients"].keys() == expected_gradients.keys()
        for name, gradient in expected_gradients.items():
            torch.testing.assert_close(
                actual["gradients"][name],
                gradient,
                rtol=GRAD_RTOL,
                atol=GRAD_ATOL,
                msg=name,
            )
        for name, parameter in expected_parameters.items():
            torch.testing.assert_close(
                actual["model"][name],
                parameter,
                rtol=PARAM_RTOL,
                atol=PARAM_ATOL,
                msg=name,
            )
    first = torch.load(tmp_path / "dp-rank0.pt", weights_only=True)
    second = torch.load(tmp_path / "dp-rank1.pt", weights_only=True)
    _assert_exact(first, second)


def _training_components(device):
    model = DistributedDataParallel(_build(device), device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return model, optimizer, scheduler


def _resume_step(model, optimizer, scheduler, sampler, cuda_generator, rank, precision):
    device = torch.device("cuda", rank)
    # Each rank owns its sampler streams. CUDA Generator drives the explicit
    # self-conditioning coin; global CPU/CUDA probes verify those RNGs too.
    batch = {name: value[rank : rank + 1].to(device) for name, value in replay_batch(sampler).items()}
    batch["self_conditioning"] = torch.rand(1, device=device, generator=cuda_generator) < 0.5
    draws = dict(cpu=torch.rand(3), cuda=torch.rand(3, device=device))
    optimizer.zero_grad(set_to_none=True)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else contextlib.nullcontext()
    with autocast:
        output = model(**batch)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    gradients = _gradients(model.module)
    optimizer.step()
    scheduler.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    return _cpu_state(dict(batch=batch, draws=draws, loss=output["loss"], gradients=gradients))


def _resume_worker(rank, port, results, precision):
    _connect(rank, port)
    try:
        device = torch.device("cuda", rank)
        model, optimizer, scheduler = _training_components(device)
        sampler = torch.Generator().manual_seed(109 + rank)
        cuda_generator = torch.Generator(device=device).manual_seed(209 + rank)
        torch.manual_seed(309 + rank)
        torch.cuda.manual_seed(409 + rank)
        aliases = parameter_aliases(model.module)
        _resume_step(model, optimizer, scheduler, sampler, cuda_generator, rank, precision)
        checkpoint = dict(
            model=_cpu_state(model.module.state_dict()),
            optimizer=_cpu_state(optimizer.state_dict()),
            scheduler=copy.deepcopy(scheduler.state_dict()),
            sampler=sampler.get_state(),
            cuda_generator=cuda_generator.get_state(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device),
            step=1,
            data_cursor=1,
            rank=rank,
            world_size=2,
            aliases=aliases,
        )
        path = f"{results}/resume-{precision}-rank{rank}.pt"
        torch.save(checkpoint, path)
        expected = _resume_step(model, optimizer, scheduler, sampler, cuda_generator, rank, precision)
        expected_model = _cpu_state(model.module.state_dict())
        expected_optimizer = _cpu_state(optimizer.state_dict())
        expected_scheduler = copy.deepcopy(scheduler.state_dict())
        restored, restored_optimizer, restored_scheduler = _training_components(device)
        saved = torch.load(path, weights_only=True)
        assert (
            saved["step"],
            saved["data_cursor"],
            saved["rank"],
            saved["world_size"],
        ) == (1, 1, rank, 2)
        restored.module.load_state_dict(saved["model"])
        restored_optimizer.load_state_dict(saved["optimizer"])
        restored_scheduler.load_state_dict(saved["scheduler"])
        restored_sampler = torch.Generator()
        restored_sampler.set_state(saved["sampler"])
        restored_cuda_generator = torch.Generator(device=device)
        restored_cuda_generator.set_state(saved["cuda_generator"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        actual = _resume_step(
            restored,
            restored_optimizer,
            restored_scheduler,
            restored_sampler,
            restored_cuda_generator,
            rank,
            precision,
        )
        _assert_exact(actual, expected)
        _assert_exact(_cpu_state(restored.module.state_dict()), expected_model)
        _assert_exact(_cpu_state(restored_optimizer.state_dict()), expected_optimizer)
        _assert_exact(restored_scheduler.state_dict(), expected_scheduler)
        assert parameter_aliases(restored.module) == aliases == saved["aliases"]
        assert torch.equal(restored_sampler.get_state(), sampler.get_state())
        assert torch.equal(restored_cuda_generator.get_state(), cuda_generator.get_state())
        # All checkpoints are per-rank. A single rank-0 RNG snapshot would not
        # restore these different diffusion/self-conditioning streams.
        torch.save(
            dict(rank=rank, precision=precision, next_step=2, passed=True),
            f"{results}/ok-{precision}-{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_two_process_nccl_strict_resume(tmp_path, precision):
    mp.spawn(_resume_worker, args=(_port(), str(tmp_path), precision), nprocs=2, join=True)
    for rank in range(2):
        result = torch.load(tmp_path / f"ok-{precision}-{rank}.pt", weights_only=True)
        assert result == dict(rank=rank, precision=precision, next_step=2, passed=True)
