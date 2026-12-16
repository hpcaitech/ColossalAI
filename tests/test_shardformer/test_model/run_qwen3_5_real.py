"""Offline real-checkpoint forward alignment and optional ZeRO-2 text training."""

import argparse
import copy
import gc
import json
from dataclasses import asdict
from pathlib import Path

import torch

from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin
from colossalai.testing import spawn
from tests.kit.model_zoo.transformers.qwen3_5_fused import fuse_gdn
from tests.kit.numerics import Trace, full_precision_matmul, judge
from tests.kit.numerics.scenarios._distributed import worker
from tests.kit.numerics.trace import repository_state
from tests.test_shardformer.test_model.run_qwen3_5_real_alignment import data_fn, kernel_counts, model_fn


@torch.no_grad()
def capture(model, batch, role):
    with full_precision_matmul():
        result = model(**batch)
    return Trace.capture({"logits": result.logits, "loss": result.loss}, role=role)


@worker
def check_model(rank, world_size, port, args):
    torch.manual_seed(20261104)
    torch.cuda.reset_peak_memory_stats()
    bf16 = args.precision == "bf16"
    model = model_fn(args.snapshot, dtype=torch.bfloat16 if bf16 else torch.float32).cuda().train()
    batch = {k: v.cuda() for k, v in data_fn(args.snapshot).items()}
    layers = model.config.text_config.layer_types.count("linear_attention")
    truth = capture(copy.deepcopy(model).double(), batch, "truth")
    gc.collect()
    torch.cuda.empty_cache()
    reference = capture(model, batch, "ref")
    model = fuse_gdn(model)
    with kernel_counts(bf16) as (fwd, _):
        test = capture(model, batch, "test")
    assert fwd.call_count == layers
    alignment = judge(test, reference, truth)
    payload = {
        "snapshot": args.snapshot,
        "repository": repository_state(),
        "world_size": world_size,
        "precision": args.precision,
        "forward_alignment": asdict(alignment),
        "forward_passed": alignment.passed,
        "fused_forward_calls": fwd.call_count,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }
    if rank == 0:
        args.out.write_text(json.dumps(payload, indent=2))
        print(alignment.format(), flush=True)
    alignment.assert_pass()
    if args.forward_only:
        return
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    target = model.model.language_model.layers[0].linear_attn.in_proj_qkv.weight
    before = target.detach().clone()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    booster = Booster(plugin=LowLevelZeroPlugin(stage=2, precision=args.precision))
    model, optimizer, *_ = booster.boost(model, optimizer)
    losses = []
    with kernel_counts(bf16) as (_, backward):
        for _ in range(args.steps):
            result = model(**batch)
            assert torch.isfinite(result.loss)
            booster.backward(result.loss, optimizer)
            for name, parameter in model.unwrap().named_parameters():
                if parameter.requires_grad:
                    gradient = optimizer.get_param_grad(parameter)
                    assert gradient is not None and torch.isfinite(gradient).all(), name
                else:
                    # ZeRO creates a gradient store for trainable parameters only.
                    assert parameter.grad is None, name
            optimizer.step()
            optimizer.zero_grad()
            losses.append(result.loss.item())
    assert torch.isfinite(target).all() and not torch.equal(before, target)
    assert backward.call_count >= layers * args.steps
    payload.update(
        losses=losses,
        fused_backward_calls=backward.call_count,
        weight_updated=True,
        training_passed=True,
        peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    if rank == 0:
        args.out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.world_size) < 1:
        parser.error("--steps and --world-size must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    spawn(check_model, args.world_size, args=args)
