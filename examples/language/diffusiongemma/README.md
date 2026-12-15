# DiffusionGemma training integration

Selected-canvas text training orchestration, shared Gemma experts, shared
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
The H20 recipe below explicitly offloads optimizer/master state to CPU, leaving
room for repeated encoder/decoder gathers. Parameter sharding remains eight-way
and parameter offload is disabled. `--offload-optim-frac` defaults to zero;
record the chosen fraction rather than treating offloaded and GPU-only runs as
the same recipe. Keep the fraction consistent when resuming.
Real checkpoints are loaded as BF16 CPU weights; reserve host RAM for all eight
copies and loading temporaries before launching. The script enables train mode
after loading so that HF gradient checkpointing actually runs.

Use only eight allocated idle GPUs in the maintained image, with a read-only
local snapshot and a personal output directory. `zero3_worker.sh` gives every
rank a separate local Triton/Inductor cache before importing Torch. Its default
root is `/tmp/diffusiongemma`; `DIFFUSIONGEMMA_CACHE_ROOT` can select personal
local storage. Explicit loopback rendezvous also works in network-isolated
containers whose hostnames cannot be resolved. Run the tiny commands first:

```bash
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29501 \
  --no-python bash examples/language/diffusiongemma/zero3_worker.sh \
  --tiny --checkpointing --offload-optim-frac 1 --steps 3 --save --output /task/results/tiny
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29502 \
  --no-python bash examples/language/diffusiongemma/zero3_worker.sh \
  --tiny --checkpointing --offload-optim-frac 1 --steps 1 \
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

The categorical sampler/loss use the merged 2D2 modules. Full official
multi-canvas/real data equivalence remains a separate integration requirement.
Real eight-GPU acceptance must record its actual offload recipe, three training
steps and the resumed step. A tiny report must not be presented as real-weight
training, convergence or multimodal full training.
