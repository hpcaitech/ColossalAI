"""Offline 0.8B/2B training and two-device gradient alignment with the shared numerical judges."""

import argparse
import importlib
import json
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

from colossalai.testing import spawn
from tests.kit.model_zoo.registry import ModelAttribute
from tests.kit.model_zoo.transformers.qwen3_5_fused import (
    causal_labels,
    fuse_gdn,
    loss_fn,
    outputs,
    prepare_text,
    tied_embeddings,
)
from tests.kit.model_zoo.transformers.qwen3_5_reference import native_reference
from tests.kit.numerics import NumericsSpec
from tests.kit.numerics.acceptance import CONFIGS
from tests.kit.numerics.scenarios import data_parallel
from tests.kit.numerics.scenarios._distributed import worker
from tests.kit.numerics.scenarios.independent_impl import check_training
from tests.kit.numerics.trace import repository_state


def model_fn(snapshot, fused=False, dtype=torch.float32):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, dtype=dtype, attn_implementation="eager", local_files_only=True
    )
    model = prepare_text(native_reference(model))
    return fuse_gdn(model) if fused else model


def data_fn(snapshot, vary=False):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = ["Explain why the sky appears blue. " * 10, "Write a short Python function that adds two numbers. " * 4]
    if vary:
        # The numerics harness reseeds the batch factory for each micro-batch.
        texts = [f"Example {int(torch.randint(10000, ()))}: {t}" for t in texts]
    batch = tokenizer(texts, padding="max_length", truncation=True, max_length=65, return_tensors="pt")
    batch = {k: v for k, v in batch.items() if k in ("input_ids", "attention_mask")}
    batch["labels"] = causal_labels(batch["input_ids"], batch["attention_mask"])
    return batch


@contextmanager
def kernel_counts(bf16):
    if bf16:
        core = importlib.import_module("colossalai.shardformer.layer._gated_delta_net_fp16")
        forward, backward = (core._block_scores_kernel, "run"), (core._block_scores_bwd_kernel, "run")
    else:
        intra = importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd")
        stable = importlib.import_module("colossalai.shardformer.layer._gated_delta_net_fp32")
        forward, backward = (intra, "chunk_scaled_dot_kkt_fwd"), (stable, "stable_chunk_bwd_dqkwg")
    with (
        patch.object(*forward, wraps=getattr(*forward)) as fwd,
        patch.object(*backward, wraps=getattr(*backward)) as bwd,
    ):
        yield fwd, bwd


def make_entry(snapshot, vary):
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).text_config
    spec = NumericsSpec(
        reference_fn=partial(model_fn, snapshot),
        tied_params=tied_embeddings(True) if config.tie_word_embeddings else (),
    )
    entry = (
        partial(model_fn, snapshot, fused=True),
        partial(data_fn, snapshot, vary=vary),
        outputs,
        loss_fn,
        ModelAttribute(has_control_flow=True, numerics=spec),
    )
    return entry, config.layer_types.count("linear_attention")


def write_report(args, report, **metrics):
    payload = {
        "snapshot": args.snapshot,
        "repository": repository_state(),
        "config": args.config,
        "data_parallel": args.data_parallel,
        "backward_objective": "output_projection",
        "passed": report.passed,
        "report": asdict(report),
        **metrics,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(report.format(), flush=True)
    report.assert_pass()


@worker
def check_single(rank, world_size, port, args):
    entry, layers = make_entry(args.snapshot, vary=False)
    recipe = CONFIGS[args.config]
    with kernel_counts(args.config == "shardformer_bf16") as (fwd, bwd):
        report = check_training(entry, recipe.plugin_fn(), recipe.mixed_precision, steps=args.steps)
    assert fwd.call_count >= layers * args.steps and bwd.call_count >= layers * args.steps
    write_report(
        args,
        report,
        steps=args.steps,
        fused_forward_calls=fwd.call_count,
        fused_backward_calls=bwd.call_count,
        peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--config", choices=("shardformer_fp32", "shardformer_bf16"), default="shardformer_fp32")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--data-parallel", action="store_true", help="Compare one two-rank step to two local micro-batches."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.data_parallel:
        entry, _ = make_entry(args.snapshot, vary=True)
        recipe = CONFIGS[args.config]
        report = data_parallel.check(entry, recipe.plugin_fn, recipe.mixed_precision, world_size=2, micro_batches=2)
        write_report(args, report, world_size=2, micro_batches=2)
    else:
        spawn(check_single, 1, args=args)
