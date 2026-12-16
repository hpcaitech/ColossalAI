"""Paired official/ColossalAI attention forward and ZeRO gradient comparison."""

import json
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist


def run_attention_parity(
    *,
    model,
    optimizer,
    booster,
    backend,
    policy,
    sample,
    official_attention,
    params,
    output,
    rank,
    world,
    seed,
    compare_mot=False,
    compare_kernel=None,
    kernel_counts=None,
):
    """Compare the same batch, weights and RNG with only the attention changed.

    This is a policy parity test using ColossalAI ZeRO for *both* backwards. It
    does not claim that the official DeepSpeed optimizer has been compared.
    """
    mot = model.unwrap().mot
    attribute = "forward" if compare_mot else "_mixed_attention"
    optimized = getattr(mot, attribute)
    ref_fn = type(mot).forward if compare_mot else official_attention
    reference = types.MethodType(ref_fn, mot)
    if getattr(optimized, "__func__", None) is ref_fn and not compare_kernel:
        raise RuntimeError("The ColossalAI policy did not replace official attention")
    grads = {}
    scalar_records = {}
    started_records = {}
    calls = {}
    variants = (
        ("reference", "kernel")
        if compare_kernel
        else ("official_mot", "colossal_mot") if compare_mot else ("official_attention", "colossal_attention")
    )
    raw = model.unwrap()
    gelu_modules = [m for m in raw.modules() if hasattr(m, "_kernel12_gelu_orig")]
    if compare_kernel and "gelu" in compare_kernel and not gelu_modules:
        raise RuntimeError("No tanh GELU modules were patched")
    orig_fast_bsh = policy.fast_bsh
    rope = getattr(raw, "_kernel12_rope", None)
    flash = getattr(raw, "_kernel12_flash_attn", None)
    checkpoint_mask = getattr(mot, "_colossal_mot_ckpt_mask", None)
    operator_records = {}
    for variant in variants:
        is_reference = variant == variants[0]
        target = reference if is_reference and (not compare_kernel or "attention" in compare_kernel) else optimized
        if compare_kernel:
            policy.fast_bsh = False if is_reference else orig_fast_bsh
            for module in gelu_modules:
                module.forward = module._kernel12_gelu_orig if is_reference else module._kernel12_gelu_accel
            if rope:
                for module, original in zip(rope["modules"], rope["originals"]):
                    module.rope_apply = original if is_reference else rope["accelerated"]
                if "enabled" in rope:
                    rope["enabled"] = not is_reference
                if "clear_cache" in rope:
                    rope["clear_cache"]()
            if flash:
                for module, original in zip(flash["modules"], flash["originals"]):
                    module.flash_attention = original if is_reference else flash["accelerated"]
            mot._colossal_mot_ckpt_mask = None if is_reference else checkpoint_mask
            policy.execution_counts.clear()
            for counts in (kernel_counts or {}).values():
                if "calls" in counts:
                    counts["calls"] = 0
                if "qk_batched" in counts:
                    counts["qk_batched"] = 0
        counter = [0]

        def counted(_mot, *args, **kwargs):
            counter[0] += 1
            return target(*args, **kwargs)

        setattr(mot, attribute, types.MethodType(counted, mot))
        optimizer.zero_grad()
        policy.clear_plan_cache()
        backend.seed(seed)
        model.unwrap()._perception_step = 0
        backend.synchronize()
        start = time.monotonic()
        with backend.autocast():
            loss, components = model(sample)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite parity loss")
        booster.backward(loss, optimizer)
        backend.synchronize()
        if counter[0] == 0:
            raise RuntimeError("Attention comparison did not execute " + variant)
        calls[variant] = counter[0]
        operator_records[variant] = dict(
            attention=dict(policy.execution_counts),
            **{name: dict(counts) for name, counts in (kernel_counts or {}).items()},
        )
        started_records[variant] = time.monotonic() - start
        scalar_records[variant] = {
            "loss": float(loss.detach()),
            "components": {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in components.items()},
        }
        if variant == variants[0]:
            for name, parameter in params.items():
                shards = optimizer.get_partitioned_gradients_by_param_id(0, id(parameter))
                if len(shards) != 1:
                    raise ValueError("Expected one ZeRO-2 gradient shard for " + name)
                grads[name] = shards[0].detach().to("cpu", copy=True)
        else:
            sum_sq_ref = sum_sq_diff = max_abs = 0.0
            worst_name, mismatch_elements, elements = "", 0, 0
            per_parameter = []
            for name, parameter in params.items():
                current = optimizer.get_partitioned_gradients_by_param_id(0, id(parameter))[0].detach().to("cpu")
                before = grads.pop(name)
                if (
                    current.shape != before.shape
                    or not torch.isfinite(current).all()
                    or not torch.isfinite(before).all()
                ):
                    raise ValueError("Invalid parity gradient for " + name)
                diff = (current - before).float()
                peak = float(diff.abs().max()) if diff.numel() else 0.0
                if peak > max_abs:
                    max_abs, worst_name = peak, name
                base2 = float(torch.sum(before.double().square()))
                diff2 = float(torch.sum(diff.double().square()))
                sum_sq_ref += base2
                sum_sq_diff += diff2
                mismatch_elements += int(torch.count_nonzero(diff))
                elements += diff.numel()
                per_parameter.append((diff2, name, peak, base2))
            per_parameter.sort(reverse=True)
            report = dict(
                rank=rank,
                world=world,
                seed=seed,
                window_index=sample["window_index"].tolist(),
                sample_position=sample["sample_position"].tolist(),
                scalars=scalar_records,
                seconds=started_records,
                attention_calls=calls,
                official_function=f"{ref_fn.__module__}.{ref_fn.__qualname__}",
                colossal_function=f"{optimized.__func__.__module__}.{optimized.__func__.__qualname__}",
                operator=compare_kernel,
                operator_calls=dict(policy.execution_counts),
                operator_records=operator_records,
                gradient=dict(
                    elements=elements,
                    unequal_elements=mismatch_elements,
                    reference_l2=sum_sq_ref**0.5,
                    difference_l2=sum_sq_diff**0.5,
                    relative_l2=(sum_sq_diff / max(sum_sq_ref, 1e-300)) ** 0.5,
                    max_abs=max_abs,
                    worst_parameter=worst_name,
                    largest_parameter_l2=[
                        dict(name=n, difference_l2=d**0.5, max_abs=m, reference_l2=b**0.5)
                        for d, n, m, b in per_parameter[:10]
                    ],
                ),
            )
            Path(output).mkdir(parents=True, exist_ok=True)
            (
                Path(output)
                / f'{"kernel" if compare_kernel else "mot" if compare_mot else "attention"}-parity-rank{rank:02d}.json'
            ).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    setattr(mot, attribute, optimized)
    policy.fast_bsh = orig_fast_bsh
    if rope and "clear_cache" in rope:
        rope["clear_cache"]()
    optimizer.zero_grad()
    dist.barrier()
