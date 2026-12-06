# DiffusionGemma training integration

Selected-canvas text training orchestration, shared Gemma experts, candidate
categorical objectives and checkpoint-budget inspection for phase-two 2C4.
See [scope, shared contract and commands](../../../docs/DIFFUSIONGEMMA-PREPARATION.md).

The training adapter is in `colossalai.shardformer.modeling.diffusion_gemma`;
this example's `training.py` preserves the original imports. Production callers
must supply a per-example objective. The common tiny numerical entry uses
`colossalai.nn.diffusion.sample_categorical_tokens` and
`colossalai.nn.loss.diffusion.categorical_diffusion_loss`; independent formulas
under `tests/test_diffusiongemma` are test-only.

## Parameter-sharded smoke entry

`train_zero3.py` runs a selected single canvas with the full text parameter set,
frozen vision, BF16 and Gemini parameter/gradient/optimizer sharding. It forces
`keep_gathered=False`, checks local chunk sizes, finite gradients and master
weights, sampled master updates and shared parameter aliases after each step.
Real checkpoints are loaded as BF16 CPU weights; reserve host RAM for all eight
copies and loading temporaries before launching. The script enables train mode
after loading so that HF gradient checkpointing actually runs.

Use only eight allocated idle GPUs in the maintained image, with a read-only
local snapshot and a personal output directory. Run the tiny commands first:

```bash
torchrun --standalone --nproc_per_node=8 \
  -m examples.language.diffusiongemma.train_zero3 \
  --tiny --checkpointing --steps 3 --save --output /task/results/tiny
torchrun --standalone --nproc_per_node=8 \
  -m examples.language.diffusiongemma.train_zero3 \
  --tiny --checkpointing --steps 1 \
  --resume /task/results/tiny/checkpoint --output /task/results/tiny-resumed
```

The tiny entry also supports `--expected-world-size 2` with two allocated ranks
for debugging. It is not eight-rank acceptance. For strict tiny restart checks,
compare each rank's final `full_local_master_sha256` and fourth-step loss against
a separate uninterrupted four-step invocation with the same seed and world size.

After eight-rank tiny succeeds, replace `--tiny` with `--model /path/to/snapshot`
for the real three-step run and its resumed step. Real weights require eight
ranks. `--save` writes model, optimizer, scheduler and per-rank CPU/CUDA/explicit
Generator RNG state and step; omit it on the resumed run to avoid a second large
checkpoint. Each invocation requires a new output directory. Rank JSON files
record losses, update witnesses, chunk sizes, GPU peaks and process peak RSS.

This synthetic response and IT template exercise training mechanics. They do
not establish full official multi-canvas/data equivalence, convergence or a
bitwise uninterrupted comparison for real weights. The script does not allocate
or reserve shared GPUs; the launcher must check locks, actual occupancy, host and
container memory, and checkpoint storage before starting it.

2D2 API consolidation, full official multi-canvas/real data equivalence and
real eight-GPU ZeRO-3 smoke remain acceptance gates. A tiny report must not be
presented as real-weight training, convergence or multimodal full training.
