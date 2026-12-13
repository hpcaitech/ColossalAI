"""Train the MiniMax-H3 t2va backbone on cached latents with Booster and FSDP."""

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.fsdp import CPUOffload, MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import TorchFSDPPlugin
from colossalai.interface import OptimizerWrapper
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.modeling.minimax_h3 import MiniMaxH3TrainingModel
from colossalai.shardformer.policies.minimax_h3 import MiniMaxH3Policy
from examples.images.minimax_h3.training import enable_deterministic_replay, training_batch


def build_model(path, tiny, rank):
    config = MiniMaxH3TrainingModel.load_config(path)
    if tiny:
        config.update(
            num_layers=1,
            num_refiner_layers=1,
            num_attention_heads=2,
            attention_head_dim=32,
            hidden_size=32,
            ffn_dim=64,
            freq_dim=16,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=4,
        )
    # Load once on the host. Other ranks receive one FSDP unit at a time, including RoPE buffers.
    if rank != 0:
        with torch.device("meta"):
            return MiniMaxH3TrainingModel.from_config(config)
    if tiny:
        return MiniMaxH3TrainingModel.from_config(config)
    return MiniMaxH3TrainingModel.from_pretrained(path, torch_dtype=torch.float32)


def apply_policy(model, backend=None):
    """Apply the H3 policy before FSDP wraps the blocks, keeping all ranks in data parallelism."""
    config = ShardConfig(enable_tensor_parallelism=False)
    model, _ = ShardFormer(config).optimize(model, policy=MiniMaxH3Policy(backend))
    return model


def fsdp_plugin(model, cpu_offload=False):
    # Keep the root in FP32 for positions, times, targets, input projections and prediction heads.
    blocks = {model.token_refiner, model.norm_out, model.context_embedder, *model.transformer_blocks}

    def wrap(module):
        if module not in blocks:
            return False
        # AdaLN applies SiLU to the original FP32 time embedding before casting internally.
        return dict(
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=module is model.context_embedder,
            )
        )

    return TorchFSDPPlugin(
        auto_wrap_policy=CustomPolicy(wrap),
        sync_module_states=True,
        param_init_fn=(
            (lambda m: m.to_empty(device=torch.cuda.current_device(), recurse=False)) if dist.get_rank() else None
        ),
        cpu_offload=CPUOffload(offload_params=cpu_offload),
    )


def checkpoint(path, model, optimizer, scheduler, *, restore):
    # Keep optimizer moments sharded instead of gathering the full AdamW state on rank zero.
    options = StateDictOptions(cpu_offload=True)
    weights, moments = get_state_dict(model, optimizer, options=options)
    state = dict(model=weights, optimizer=moments, scheduler=scheduler.state_dict())
    if restore:
        dcp.load(state, checkpoint_id=path)
        set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=moments, options=options)
        scheduler.load_state_dict(state["scheduler"])
    else:
        dcp.save(state, checkpoint_id=path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="H3 Diffusers transformer directory")
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="Prepared .safetensors files")
    parser.add_argument("--out", type=Path, help="Write a sharded training checkpoint after the last step")
    parser.add_argument("--export", action="store_true", help="Also gather Diffusers weights on rank zero")
    parser.add_argument("--steps", type=int, default=3, help="Total steps, including restored steps")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--backend", choices=["auto", "sdpa", "fa2", "fa3"])
    parser.add_argument("--logit-normal", action="store_true", help="Sample independent shifted logit-normal times")
    parser.add_argument("--video-shift", type=float, default=1.0)
    parser.add_argument("--audio-shift", type=float, default=1.0)
    parser.add_argument("--cpu-offload", action="store_true", help="Keep FSDP shards and optimizer state on the host")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic algorithms for exact replay")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--tiny", action="store_true", help="Randomly initialize a reduced backbone")
    args = parser.parse_args()
    if args.export and not args.out:
        parser.error("--export requires --out")
    if args.deterministic:
        enable_deterministic_replay()
    colossalai.launch_from_torch(seed=args.seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    backbone = build_model(args.model, args.tiny, rank).train()
    backbone = apply_policy(backbone, args.backend)
    backbone.enable_gradient_checkpointing()
    booster = Booster(plugin=fsdp_plugin(backbone, args.cpu_offload))
    # Creating AdamW earlier keeps every original parameter alive while FSDP replaces it.
    model, *_ = booster.boost(backbone)
    optimizer = OptimizerWrapper(torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer.unwrap(), step_size=1, gamma=0.99)
    if args.resume:
        checkpoint(args.resume / "training", model.unwrap(), optimizer.unwrap(), scheduler, restore=True)
    if args.steps <= scheduler.last_epoch:
        parser.error("--steps must exceed the restored step")
    for step in range(scheduler.last_epoch, args.steps):
        index = step * world + rank
        cached = load_file(args.samples[index % len(args.samples)])
        batch = training_batch(
            **cached,
            patch_size=backbone.config.patch_size,
            generator=torch.Generator().manual_seed(args.seed + index),
            logit_normal=args.logit_normal,
            video_shift=args.video_shift,
            audio_shift=args.audio_shift,
        )
        outputs = model(**{key: value.cuda() for key, value in batch.items()})
        losses = torch.stack([outputs["video_loss"], outputs["audio_loss"]]).detach()
        dist.all_reduce(losses, op=dist.ReduceOp.AVG)
        if not torch.isfinite(losses).all():
            raise FloatingPointError(f"Non-finite modality loss at step {step + 1}")
        booster.backward(outputs["loss"], optimizer)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if rank == 0:
            print(f"step {step + 1}: video={losses[0].item():.8f}, audio={losses[1].item():.8f}", flush=True)
    if args.out:
        checkpoint(args.out / "training", model.unwrap(), optimizer.unwrap(), scheduler, restore=False)
        if args.export:
            booster.save_model(model, str(args.out / "diffusion_pytorch_model.safetensors"), use_safetensors=True)
        if rank == 0:
            backbone.save_config(str(args.out))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
