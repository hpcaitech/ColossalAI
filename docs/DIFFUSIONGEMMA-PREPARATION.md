# DiffusionGemma training integration

Phase-two task 2C4 now integrates the merged 2C3 shared Gemma experts from
main `da3df39e66ed7053cc9e7dc89f4f1b3990acbfe0`. Runtime results belong
to their exact tested commits; registration alone does not establish L2 or
eight-GPU real-weight training acceptance.

## Implemented boundary

`colossalai/shardformer/modeling/diffusion_gemma.py` accepts an already selected,
corrupted canvas, clean encoder tokens, explicit labels/masks and a
self-conditioning decision per example. It performs clean encoding, a detached
first decoder pass, a trainable second decoder pass and a separate encoder AR
projection. Every forward builds its own differentiable encoder cache. No
randomness is drawn in forward.

This is a selected-canvas, text-training correctness path. It retains a full
clean KV cache and supplies explicit decoder masks hiding all current/future
clean targets. It is not an optimized long-sequence cache or a complete port of
Google's multi-canvas JAX data pipeline. Vision modules remain native and must
be explicitly frozen using `freeze_non_text(backbone)`.

`DiffusionGemmaPolicy` reuses the Gemma native-kernel/TP=1 restrictions.
Native HF top-level classes and the library training wrapper have automatic
policy lookup. Explicit DiffusionGemma expert matching reuses the merged
`Gemma4GroupedExperts`, shared dispatcher/grouped GEMM and native Gemma combine
order. Replacements preserve Parameter identities, state_dict keys and the
encoder/decoder aliases; EP remains 1. The example's original training module
reexports the library adapter for compatibility.

## Shared objective contract for 2D2

The training model **requires** an objective callback. It has no production
loss fallback:

```python
per_example = objective(logits, labels, valid_mask)  # shape (batch,)
```

Labels are unshifted vocabulary IDs at the logits positions. The caller prepares
the encoder's next-token labels and supervision mask separately. The objective
returns one masked, normalized loss per example. The wrapper takes
`mean(decoder_per_example + encoder_per_example)`, matching the equal component
weights of the pinned official full-SFT example. Unequal valid-token counts do
not turn this into a global token average.

Before production integration, 2D2 must expose or confirm:

- Uniform categorical corruption with the official linear alpha schedule and
  endpoint-safe time sampling. Selected noise may happen to equal a clean token.
- Separate clean targets, corruption decisions, valid masks and selected-canvas
  supervision. All selected valid targets contribute, including unchanged ones.
- Unweighted masked CE with per-example reduction, distinct from LLaDA's 1/p
  loss. Empty targets contribute differentiable zero.
- Explicit/replayable timestep, Bernoulli decisions, uniform vocabulary noise,
  canvas selection and self-conditioning decisions. Sampler state must be
  serializable per rank.

The merged [2D2 PR #6569](https://github.com/hpcaitech/ColossalAI/pull/6569)
provides masked LLaDA/LLaDA2 objectives. This branch extends those same shared
modules with categorical sampling and an unweighted per-example loss adapter.
`tests/test_diffusiongemma/reference.py` contains **test-only** formulas and
draws; importing it into a production trainer is not a supported integration.
No messages or interface agreement with the owner are implied by this document.

## Shared categorical extension

The categorical APIs extend the merged 2D2 modules. Existing masked sampler,
LLaDA and dFactory loss defaults retain their original behavior:

- `colossalai.nn.diffusion.sample_categorical_tokens(..., vocab_size=..., target_mask=...)` uses a
  uniform vocabulary draw and linear keep schedule. Explicit timestep/keep/noise
  draws consume no RNG; a supplied Generator can be saved/restored per rank.
  The returned corruption event may leave the same ID and never defines the
  supervision mask. Random times avoid endpoints; explicit replay permits them.
- `colossalai.nn.loss.diffusion.categorical_diffusion_loss(logits, labels, valid_mask)` returns a vector of
  per-example unweighted CE, including differentiable zero for empty targets.
  FP16/BF16 accumulation is FP32, and FP64 is retained for truth checks.

The loss calls the merged `masked_diffusion_loss` with unit loss weights and
`reduction="none"`. It supplies clean labels for every supervised position,
using -100 elsewhere. The unit weights disable 1/p weighting; actual noise
probabilities must not be passed as those weights. The wrapper still averages
encoder and decoder per-example losses with their separate denominators.

`colossalai.nn.diffusion_categorical` remains a compatibility reexport. Production
and common numerical callers use the shared modules directly. Independent
formula, gradient and multi-step update tests cover the bridge, while the
existing masked-objective tests protect its defaults. This integration is local
until reviewed and merged; it does not establish full official multi-canvas or
real-weight acceptance.

Expert parameter lifecycles use main's `gemini_param_op` at single-weight grouped
linear granularity. The earlier local whole-MLP lifecycle wrapper is removed.

## Common numerical runner

The entry `transformers_diffusiongemma_for_block_diffusion` compares shared
experts/shared CE against native HF eager experts and an independently written
logsumexp CE. It declares every actual encoder/decoder/LM-head parameter alias,
router diagnostics and non-reentrant GC. Random draws happen in data generation.
FP16 uses the explicitly calibrated initial scale 1024 equally for reference
and candidate; the native/plugin default 65536 overflowed in DDP/Gemini probes.
Overflow or skipped steps still fail. FSDP's default single flat unit preserves
original parameters when frozen vision and trainable text parameters are mixed;
fully trainable models retain the existing flat-parameter behavior.

```bash
python -m tests.kit.numerics.acceptance \
  --entry transformers_diffusiongemma_for_block_diffusion \
  --checks blank_control,independent_impl,data_parallel,resume \
  --out diffusiongemma-tiny.json
```

The entry compares logits/component losses and opts in to
`NumericsSpec(use_model_loss=True)`: every training, DP and resume run backpropagates
the actual scalar loss while retaining all output comparisons. Default entries
continue to use the tool's random projection. A missing, detached or non-scalar
selected `loss` fails explicitly. Reports record `backward_objective`.
`TokenLoss` is absent because global token normalization changes this objective.
Neither common resume report by itself
proves custom sampler/real data cursor restoration; native per-rank tests cover
RNG replay separately, and production data lifecycle integration is pending.

## Pinned reference and hazards

Upstream source revisions and source hashes are recorded in
`tests/fixtures/diffusiongemma/sources.json`. Sources:

- [Google SFT model and EncoderARLoss](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/diffusion/hackable_diffusion_adapter/hd/sft_model.py).
- [Google full-SFT configuration](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/diffusion/hackable_diffusion_adapter/configs/sft_sudoku_full.py).
- [NoWeightDiscreteLoss](https://github.com/google/hackable_diffusion/blob/3d780c6c750cd8618bcab1287c0873445dae1197/hackable_diffusion/lib/training/discrete_loss.py).
- [HF model](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/diffusion_gemma/modeling_diffusion_gemma.py).

CPU probes exposed these integration details:

1. HF 5.17's config describes `vision_config=None`, but the model constructor
   unconditionally builds the vision tower. The tiny uses a small frozen native
   vision configuration rather than deleting modules or patching Transformers.
2. Set `experts_implementation="eager"` on the **composite config**, as well as
   the text config. Otherwise HF can select grouped MM, which rejects FP64
   inputs and cannot serve as the numerical truth implementation.
3. Google's SFT disabled self-conditioning branch uses zero logits. HF's
   `self_conditioning_mask=False` instead zeros the resulting soft embedding.
   These represent different inputs. The adapter passes explicit zero logits.
4. A config-created sliding cache can evict the prefix of an earlier selected
   canvas. The correctness path uses full dynamic cache layers and explicit
   visibility masks; cache gradients are retained.
5. Perturbing future clean tokens can change expert routing/GEMM batch shapes
   and introduce FP32 rounding noise. The exact perturbation test uses eager
   FP64 expert math; a separate FP32 activation-gradient test requires exactly
   zero gradient at every current/future encoder input, proving graph isolation.
6. Long padding can leave a sliding-window encoder query with no valid keys;
   an FP64 mask downcast inside HF's FP32 softmax then causes NaN gradients.
   Explicit causal/sliding masks give invalid queries a self-only fallback.
   Valid queries still cannot attend to padding. FP32/FP64 empty-canvas and
   long-padding regressions check finite loss and every expected gradient.

The tests validate mathematical loss formulas against independent PyTorch CE,
not a running JAX/Kauldron training job. Full official multi-canvas equivalence
remains an integration requirement.

## CPU commands

Use the maintained development image with no GPUs, a separate personal source
directory and read-only shared model cache. For example, inside such a container:

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FAST_TEST=0 FAST_MODE=0
python -m pytest -q -rs tests/test_diffusiongemma --junitxml=cpu.xml
```

The suite covers three optimizer steps, GC on/off, detached self-conditioning,
encoder cache/input gradients, read-only cache, parameter aliases, native
policy identity, HF readback, full CPU optimizer/scheduler/sampler resume and
two-process Gloo versus single-process gradient accumulation. CPU Gloo is not
CUDA/NCCL or Gemini/FSDP acceptance. The suite is selected by the existing CPU
gate; existing gates and permissions are preserved.

To inspect the cached real model's parameter budget without loading weights:

```bash
python -m examples.language.diffusiongemma.inspect_checkpoint \
  --snapshot /cache/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b \
  --out checkpoint-meta.json
```

This probe requires zero visible GPUs, constructs only meta Parameters, counts
unique trainable/frozen Parameters and aliases, checks shard presence/stat and
hashes config.json. It does not load or rehash real weight bodies. Its 16-byte
per-parameter estimate excludes activations, logits, buffers, communication,
chunk padding and loading/optimizer temporaries.

## Native CUDA baseline preparation

The single-GPU suite in `tests/test_diffusiongemma/test_cuda_preparation.py`
checks the existing native-HF selected-canvas adapter on FP32/BF16 CUDA:
three optimizer steps with GC/self-conditioning on/off, exact GC gradient
replay, cache visibility and gradients, padding/empty targets and TP=1 policy
identity. It uses the explicitly test-only objective and native eager experts.
Most cases retain native HF experts; the policy case now exercises shared
experts. This bounded structural probe
does not establish shared-candidate L2 acceptance or production readiness.

Run only on allocated, idle devices in the maintained image, for example:

```bash
python -m pytest -q -rs tests/test_diffusiongemma/test_cuda_preparation.py \
  --junitxml=cuda-native.xml
```

GPU resource guards are skips in CPU jobs, not successful CUDA validation.
Record the exact commit, environment, selected GPU UUIDs, command, exit code
and JUnit when actually running this suite.

`tests/test_diffusiongemma/test_cuda_distributed.py` separately prepares a
two-GPU NCCL baseline: FP32 DDP versus single-GPU microbatch accumulation with
unequal target lengths, and FP32/BF16-autocast DDP checkpoint replay. DP uses
fixed FP32 gradient tolerances `rtol=2e-5, atol=2e-7` and parameter tolerances
`rtol=2e-5, atol=1e-7` for collective/serial reduction roundoff. Same-rank
resume requires exact equality of the next batch, RNG draws, loss, gradients,
weights, optimizer and scheduler states. Each rank saves its own CPU/CUDA and
explicit sampler/Generator states. This uses native PyTorch DDP/AdamW, not
ColossalAI plugin checkpointing or the common numerical acceptance runner.

```bash
python -m pytest -q -rs tests/test_diffusiongemma/test_cuda_distributed.py \
  --junitxml=cuda-native-ddp.xml
```

## Remaining integration and acceptance gates

The [example README](../examples/language/diffusiongemma/README.md#parameter-sharded-smoke-entry)
describes the committed `train_zero3.py` entry. Its forced parameter sharding is
a separate check from the common tiny numerical matrix: small default Gemini
chunks may remain gathered. A successful common report alone does not prove
eight-rank ZeRO-3, real-weight loading or training. Record these runs separately.

1. Validate the categorical extension of the merged 2D2 API on the final commit,
   including existing LLaDA/LLaDA2 behavior. 2C3 expert reuse is implemented;
   do not port the test reference into production.
2. Confirm the selected-canvas preparation against official multi-canvas
   masking/cache/position semantics and real tokenizer/template examples.
3. Complete final-commit common numerical acceptance for the registered
   entry, preserving all ties and the per-example objective. Do not apply
   `data_parallel_tokens` or global token normalization to this loss.
4. Run final CPU regression, then CUDA L1 and the required single/two-GPU L2
   matrix including low precision, CPU offload and strict resume.
5. Only after L2, run eight-GPU tiny Gemini preflight, then the actual 26B
   checkpoint with `shard_param_frac=1.0`, BF16 and DP=8. Record three optimizer
   steps and save/resume plus one further step. Actual resource checks,
   distributed initialization/loading and memory bounds are separate gates.

Publish only validated final-commit reports through the existing common runner,
with their exact scope and remaining gates, under
`/mnt/beegfs/ColossalAI/shared-results/numerics/2C/<entry>/`.
