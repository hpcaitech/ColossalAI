# MiniMax-H3 text-to-audio-video training

This example trains both velocity heads of the Diffusers FL2VA backbone using cached video, stereo audio and caption features. It supports data parallelism with TP=PP=1. The native transformer owns the joint sequence layout, RoPE, text refiner and output heads. The FSDP example and ShardFormer policy share a processor that can replace the main blocks' joint attention with ColoAttention. Omitting `--backend` keeps the native Diffusers processor in the example. Passing `--backend fa3` requires a compatible GPU and an installed FA3 build.

## Prepare a sample

Install the repository dependencies (Diffusers 0.40.0) and make FFmpeg available on PATH. Supply a locally available [MiniMax-H3 snapshot](https://huggingface.co/MiniMaxAI/MiniMax-H3) with its tokenizer, processor, text encoder, both VAEs and FL2VA transformer. Use weights and media under their applicable licenses.

```bash
python -m examples.images.minimax_h3.prepare \
    --model "$H3" --video clip.mp4 --caption "A description of this clip" \
    --frames 22 --size 256 --out clip.safetensors
```

Choose `17*n + 5` frames and a crop size divisible by 32. The encoder aligns both streams to the same timeline at 24 fps and 32 kHz, runs the frozen Qwen3-VL conditioner and encodes the two modalities with their respective VAEs. Choose a clip with a stereo soundtrack and at least the requested duration. The cache contains normalized video latents, stereo audio latents and caption embeddings. Encoders run sequentially, outside the training loop.

## Train and resume

```bash
torchrun --nproc-per-node=2 -m examples.images.minimax_h3.train \
    --model "$H3/transformer" --samples clip.safetensors --tiny --backend fa3 --deterministic \
    --steps 3 --out step3

torchrun --nproc-per-node=2 -m examples.images.minimax_h3.train \
    --model "$H3/transformer" --samples clip.safetensors --tiny --backend fa3 --deterministic \
    --resume step3 --steps 5 --out step5 --export
```

`--tiny` randomly initializes a reduced backbone with the checkpoint's input and output dimensions. Without it, rank zero loads the pretrained transformer in FP32 on the host. Other ranks start on the meta device. Booster wraps each main block separately with FSDP. The text projection, refiner, main blocks and final modulation compute in BF16. Positions, timestep features, audio and video projections, targets, loss and optimizer states retain FP32 precision. The model uses activation checkpointing.

For a full-weight smoke test on a host with ample RAM, run the following command. The 33.1B model needs about 494 GiB for FP32 parameters, gradients and AdamW moments together, before temporary buffers. `--cpu-offload` moves the shards and optimizer step to host memory. Use at least two GPUs for sharding. One process uses `NO_SHARD`. Omit `--cpu-offload` when the shards fit on the GPUs.

```bash
torchrun --nproc-per-node=2 -m examples.images.minimax_h3.train \
    --model "$H3/transformer" --samples clip.safetensors --backend fa3 --cpu-offload --steps 1
```

`--out` saves a sharded PyTorch distributed checkpoint (model, AdamW and StepLR). Omitting it runs without saving. `--export` additionally gathers the weights on rank zero for `MiniMaxH3Transformer3DModel.from_pretrained("step5")`. Keep the model, sample order, seed, world size, backend and sampling options fixed when resuming. The global step and rank determine the next sample and noise. Use `--deterministic` on both runs for exact replay.

The example defines a training baseline. Each packed layout has one independent time per modality, uniform on [0, 1] by default. To experiment with shifted logit-normal sampling, pass `--logit-normal --video-shift 3 --audio-shift 1`. Each time is `sigmoid(z - log(shift))` with an independent standard normal draw. These are training options, separate from inference scheduling. Both modes use `x_t = t * clean + (1-t) * noise` and predict `clean - noise`. The loss averages each modality's squared error separately and weights the two means equally.

## Verify

```bash
python -m pytest -q tests/test_shardformer/test_model/test_minimax_h3.py -k 'not gpu and not booster'
COLOSSALAI_TEST_ATTENTION_BACKEND=fa3 python -m pytest -q \
    tests/test_shardformer/test_model/test_minimax_h3.py
python -m tests.kit.numerics.acceptance --entry diffusers_minimax_h3 --out h3-l2.json
python -m tests.kit.benchmark.run --entry diffusers_minimax_h3 --size tiny --weights random \
    --config hybrid_zero2_bf16 --micro-batch 1 --implementation fa3 \
    --compare implementation=default --out h3-benchmark.json
```

The numerical entry uses the real model loss and native Diffusers reference with identical weights, inputs, noise and deterministic reductions. Use two GPUs for data-parallel checks. The targeted operator test records the FA3 call and compares forward and backward against the native block. The tiny benchmark compares two implementations at identical packed sequence length, precision and plugin settings.

### Pretrained 33.1B throughput

Run on eight idle H20 GPUs with the published transformer checkpoint cached on the host.

```bash
python -m tests.kit.benchmark.run --entry diffusers_minimax_h3 --size 33b --weights pretrained \
    --config h3_fsdp_bf16 --compare config=h3_pytorch_fsdp2_bf16 --optimizer adamw_no_foreach \
    --devices 8 --gradient-checkpointing \
    --seq-len 5912 --micro-batch 1 --warmup-steps 5 --timed-steps 20 --repeats 2
```

Both paths use native Diffusers attention, the same BF16 blocks, FP32 root and gradient reduction, and AdamW created after sharding. Only the ColossalAI path uses Booster. Rank zero loads the weights. Each rank reuses one seeded synthetic batch with 5,328 video patches (37 × 12 × 12), 414 stereo audio rows and 170 text rows. Throughput counts all 5,912 rows and excludes encoding, data loading and checkpoint I/O. The default 17-row layout is for smoke tests. Use one sample per device for MFU. The formula counts a separate timestep table per sample, while a larger batch shares that table.
