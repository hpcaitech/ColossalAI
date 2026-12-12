"""Eight-rank selected-canvas text smoke: Gemini ZeRO-3, save and restart.

This validates training mechanics, not convergence or full JAX multi-canvas
equivalence. --tiny is a structural fixture; --model loads local real weights.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, DiffusionGemmaForBlockDiffusion

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.nn.diffusion import sample_categorical_tokens
from colossalai.nn.loss.diffusion import categorical_diffusion_loss
from colossalai.nn.optimizer import HybridAdam
from colossalai.shardformer.modeling.diffusion_gemma import (
    DiffusionGemmaTrainingModel,
    freeze_non_text,
    parameter_aliases,
    replace_diffusion_gemma_experts,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true")
    source.add_argument("--model", help="Read-only local official snapshot")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="Checkpoint directory from an earlier invocation")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
        "--offload-optim-frac",
        type=float,
        default=0.0,
        help="Fraction of optimizer/master state placed on CPU; parameter sharding is unchanged",
    )
    parser.add_argument(
        "--expected-world-size",
        type=int,
        choices=[2, 8],
        default=8,
        help="Two ranks are permitted only for tiny entry debugging; real weights require eight",
    )
    parser.add_argument("--save", action="store_true", help="Save a model/optimizer/RNG checkpoint after this run")
    args = parser.parse_args()
    if not 0.0 <= args.offload_optim_frac <= 1.0:
        parser.error("--offload-optim-frac must be finite and between zero and one")
    if args.steps < (1 if args.resume else 3):
        parser.error("Use at least three initial optimizer steps, or one resumed step")
    if not args.tiny and args.expected_world_size != 8:
        parser.error("Real-weight smoke requires eight ranks")
    return args


def prepare_tokens(args):
    if args.tiny:
        return torch.tensor([2, 7, 11, 13]), torch.tensor([17, 19, 23, 29])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain how plants convert sunlight into energy."}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not 1 <= len(prompt) <= 128:
        raise ValueError("The fixed smoke prompt must fit within 128 tokens")
    response = tokenizer.encode(
        "Plants use sunlight, water and carbon dioxide to produce sugars through photosynthesis. ",
        add_special_tokens=False,
    )
    if not response:
        raise ValueError("Empty smoke response")
    return torch.tensor(prompt), torch.tensor((response * (256 // len(response) + 1))[:256])


def smoke_batch(prompt, response, vocab_size, generator):
    """One fully valid canvas; AR supervision covers the response only."""
    sampled = sample_categorical_tokens(
        response[None],
        vocab_size=vocab_size,
        target_mask=torch.ones_like(response[None], dtype=torch.bool),
        generator=generator,
    )
    clean = torch.cat((prompt, response))[None]
    ar_mask = torch.zeros_like(clean, dtype=torch.bool)
    ar_mask[:, len(prompt) - 1 : -1] = True
    return dict(
        clean_input_ids=clean,
        valid_mask=torch.ones_like(clean, dtype=torch.bool),
        prefix_lengths=torch.tensor([len(prompt)]),
        noisy_canvas_ids=sampled["noisy_input_ids"],
        canvas_labels=response[None],
        canvas_mask=sampled["target_mask"],
        encoder_labels=torch.cat((clean[:, 1:], clean[:, -1:]), dim=1),
        encoder_target_mask=ar_mask,
        self_conditioning=torch.rand(1, generator=generator) < 0.5,
    )


def witness(chunk):
    value = chunk.payload
    # FP32 linspace can round a large shard's last valid index up to numel.
    # Keep the sampling arithmetic in int64, including both endpoints.
    indices = torch.arange(min(32, value.numel()), device=value.device, dtype=torch.long)
    indices = indices * (value.numel() - 1) // max(indices.numel() - 1, 1)
    return value[indices].detach().clone()


def main():
    args = arguments()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Smoke evidence requires committed clean source")
    if int(os.environ.get("WORLD_SIZE", "1")) != args.expected_world_size:
        raise ValueError(f"Expose exactly {args.expected_world_size} allocated ranks")
    torch.set_float32_matmul_precision("highest")
    colossalai.launch_from_torch(seed=args.seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    report = dict(
        status="running",
        commit=sha,
        rank=rank,
        world_size=world,
        args=vars(args),
        steps=[],
        torch=torch.__version__,
        scope="selected single canvas, full text parameters, frozen vision",
        sharding=dict(
            plugin="Gemini",
            precision="bf16",
            shard_param_frac=1.0,
            offload_optim_frac=args.offload_optim_frac,
            offload_param_frac=0.0,
        ),
    )
    report_path = output / f"rank-{rank}.json"
    try:
        prompt, response = prepare_tokens(args)
        if args.tiny:
            from tests.test_diffusiongemma.reference import tiny_diffusiongemma

            backbone = tiny_diffusiongemma()
        else:
            # Load BF16 weights on CPU, never a full FP32 model on each GPU.
            # The launcher must reserve sufficient host/container RAM for all
            # eight CPU copies and loading/master-weight temporaries.
            backbone = DiffusionGemmaForBlockDiffusion.from_pretrained(
                args.model,
                dtype=torch.bfloat16,
                device_map="cpu",
                local_files_only=True,
                attn_implementation="eager",
                experts_implementation="eager",
            )
            report["config_sha256"] = hashlib.sha256((Path(args.model) / "config.json").read_bytes()).hexdigest()
        freeze_non_text(backbone)
        model = replace_diffusion_gemma_experts(DiffusionGemmaTrainingModel(backbone, categorical_diffusion_loss))
        # from_pretrained returns eval mode, unlike the tiny config constructor.
        # HF checkpointing runs only in train mode.
        model.train()
        if args.checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        aliases = parameter_aliases(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        report.update(
            text_parameters=sum(p.numel() for p in trainable),
            alias_groups=len(aliases),
            frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
            prompt_tokens=len(prompt),
            canvas_tokens=len(response),
        )
        # Force genuine parameter sharding even for tiny fixtures.
        chunk_size = max(p.numel() for p in trainable) if args.tiny else 32 * 1024**2
        chunk_size += -chunk_size % world
        plugin = GeminiPlugin(
            precision="bf16",
            placement_policy="static",
            shard_param_frac=1.0,
            offload_optim_frac=args.offload_optim_frac,
            offload_param_frac=0.0,
            chunk_config_dict={world: dict(chunk_size=chunk_size, keep_gathered=False)},
            enable_gradient_accumulation=False,
            enable_async_reduce=False,
            max_prefetch=0,
        )
        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(trainable, lr=args.lr, weight_decay=0.01)
        assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in trainable}
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        model, optimizer, _, _, scheduler = booster.boost(model, optimizer, lr_scheduler=scheduler)
        assert parameter_aliases(model.unwrap()) == aliases
        manager = model.chunk_manager
        chunks = [c for group in manager.chunk_groups.values() for c in group if c.dtype == torch.bfloat16]
        assert chunks and all(not c.keep_gathered and c.pg_size == world for c in chunks)
        masters = [c.paired_chunk for c in chunks]
        assert all(c is not None and c.dtype == torch.float32 for c in masters)
        assert sum(c.payload.numel() for c in masters) * world == sum(c.chunk_size for c in masters)
        report["chunks"] = dict(
            count=len(chunks),
            full_elements=sum(c.chunk_size for c in chunks),
            local_elements=sum(c.payload.numel() for c in chunks),
            keep_gathered=False,
            master_devices=sorted({str(c.payload.device) for c in masters}),
        )
        generator = torch.Generator().manual_seed(args.seed + 1009 * rank)
        start = 0
        if args.resume:
            previous = Path(args.resume)
            booster.load_model(model, str(previous / "model"))
            booster.load_optimizer(optimizer, str(previous / "optimizer"))
            booster.load_lr_scheduler(scheduler, str(previous / "scheduler.pt"))
            saved = torch.load(previous / f"rng-{rank}.pt", weights_only=True)
            assert saved["world_size"] == world and saved["rank"] == rank
            generator.set_state(saved["generator"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
            start = saved["step"]
            report["restored_step"] = start
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(start, start + args.steps):
            begun = time.monotonic()
            optimizer.zero_grad()
            manager.overflow_counter.zero_()
            before = [witness(c) for c in masters]
            batch = {
                k: v.to(device)
                for k, v in smoke_batch(prompt, response, backbone.config.text_config.vocab_size, generator).items()
            }
            loss = model(**batch)["loss"]
            assert torch.isfinite(loss), "Non-finite loss"
            booster.backward(loss, optimizer)
            overflow = manager.overflow_counter.detach().clone()
            dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
            assert overflow.item() == 0, "Non-finite sharded gradients"
            optimizer.step()
            scheduler.step()
            report["optimizer_state_devices"] = sorted(
                {
                    str(value.device)
                    for state in optimizer.optim.state.values()
                    for value in state.values()
                    if torch.is_tensor(value)
                }
            )
            assert manager.accessed_mem == 0, "Gathered chunks leaked after the training step"
            assert all(torch.isfinite(c.payload).all() for c in masters), "Non-finite FP32 master shard"
            changed = sum(not torch.equal(old, witness(c)) for old, c in zip(before, masters))
            assert changed > 0, "No sampled FP32 master shard update"
            assert parameter_aliases(model.unwrap()) == aliases
            report["steps"].append(
                dict(
                    step=step + 1,
                    loss=loss.detach().item(),
                    changed_chunk_samples=changed,
                    seconds=time.monotonic() - begun,
                )
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        checkpoint = output / "checkpoint"
        if args.save:
            booster.save_model(model, str(checkpoint / "model"), shard=True, size_per_shard=1024, use_safetensors=True)
            booster.save_optimizer(optimizer, str(checkpoint / "optimizer"), shard=True, size_per_shard=1024)
            booster.save_lr_scheduler(scheduler, str(checkpoint / "scheduler.pt"))
            dist.barrier()
            torch.save(
                dict(
                    rank=rank,
                    world_size=world,
                    step=start + args.steps,
                    generator=generator.get_state(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device),
                ),
                checkpoint / f"rng-{rank}.pt",
            )
        report.update(
            status="passed",
            checkpoint=str(checkpoint) if args.save else None,
            max_allocated=torch.cuda.max_memory_allocated(device),
            max_reserved=torch.cuda.max_memory_reserved(device),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        )
        if args.tiny:
            digest = hashlib.sha256()
            for chunk in masters:
                digest.update(chunk.payload.detach().cpu().contiguous().numpy().tobytes())
            report["full_local_master_sha256"] = digest.hexdigest()
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
