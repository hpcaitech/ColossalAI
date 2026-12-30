# The L2 report on Ascend 910B2

`acceptance.py` runs on Ascend as it does on CUDA, with one difference that is not optional and is described
first. Read `README.md` for the judging rules and the report fields; everything there applies here unchanged.

## The float64 truth runs on the CPU, and that is not a compromise

The 910B2 Cube unit has no float64 matmul. A float64 tensor builds on the device and keeps its dtype, but the
first matrix multiply raises `Unsupported data types for Cube`. `capture.training.reference_device` therefore
probes the device once and runs the float64 truth on the CPU where the probe fails.

Only the truth moves. `ref` runs at the tested precision on the board, which is what keeps the `RecipeMismatch`
guard in `scenarios/independent_impl.py` meaningful: it compares the dtypes and device types of `test` against
`ref`, and both are on the device under test.

The truth is the same arithmetic wherever it runs, so this costs the report nothing. It does cost time: the
float64 run is on CPU cores. `--cache-dir` keeps it and reuses it across configurations of one entry.

Be aware of one thing while reading any float64 result on this hardware: `torch_npu` prints
`Device do not support double dtype now, dtype cast replace with float` for some operations. A truth that was
silently computed in float32 would be worse than one that raises, because the baseline error it defines would be
wrong rather than missing. That is why the fallback is a device decision and not a dtype cast.

## Your entry does not need a NumericsSpec, but it is sharper with one

`acceptance._spec` is `(attribute.numerics if attribute is not None else None) or NumericsSpec()`, so **any
model_zoo entry runs** and an entry that declares nothing is judged by the defaults. This is the opposite of the
benchmark side, where `benchmark/config/model.py:spec_of` raises `<entry> declares no ModelAttribute.benchmark`
and an entry without a spec cannot run at all. Do not add a `NumericsSpec` merely to get a report.

What a spec buys is a sharper report:

```python
ModelAttribute(numerics=NumericsSpec(routers=Routers(select=is_router, top_k=...)))
```

`routers` records which experts the first forward used, `tied_params` keeps tied weights from being counted twice,
`prepare_fn` freezes submodules that should not train, and `token_loss` is what the `data_parallel_tokens` check
needs — without it that check is `not_run` for every configuration, which is the `not_run 14` every report on this
host currently shows.

Search for `NumericsSpec(`, not for `numerics=`: both `ModelAttribute(numerics=...)` and
`attributes.numerics = NumericsSpec(...)` are in use, and grepping the keyword form finds only half of them.

## Running one entry

```bash
python -m tests.kit.numerics.acceptance --entry <your entry> --out <YYYYMMDD>-<commit8>.json
```

Take boards the way the rest of this repository does, and hold the device pool's lock for the run. Do not pin a
board by hand: the host is shared with other people's training jobs, and the pull request gate and the nightly
run both choose boards through `tests/kit/npu_devices.py`.

```bash
cards=$(python -c "from tests.kit.npu_devices import choose_cards; print(','.join(map(str, choose_cards(None, None, 2))))")
flock -w 120 "$COLOSSAL_NPU_LOCK" env ASCEND_RT_VISIBLE_DEVICES=$cards python -m tests.kit.numerics.acceptance ...
```

`COLOSSAL_NPU_LOCK` is the one lock this host shares between the CI runner, the nightly run and anything run by
hand — on our NPU runner it is `/var/tmp/colossalai-npu-ci.lock`. Two schedulers holding two different
locks is the same as holding none, so take that one and no other. `flock -w 120` queues for two minutes and then
fails rather than waiting forever: a timeout means the host was busy, not that anything is wrong with your code.

Two boards, not one: the `data_parallel` and `data_parallel_tokens` checks need two, and with one board they are
reported `not_run`, which is partial L2 coverage rather than a pass.

Budget most of an hour per entry, and remember that the lock is held for all of it. Measured on this host, two
boards, all checks and all configurations:

| entry | profile | wall clock |
| --- | --- | --- |
| `transformers_qwen3_moe_for_causal_lm` | `gdn` | 46 min |
| `transformers_qwen3_5_for_causal_lm` | `gdn` | 54 min |
| `transformers_qwen3_5_moe_for_causal_lm` | `gdn` | 52 min |

Run them when the host is quiet, take the lock once per entry rather than once for all three, or split a run by
`--configs` and `--checks`.

Use the FLA image (`gdn`) rather than `core` for anything that reaches a gated-delta-rule layer or the NPU MoE
backend. `colossalai/moe/_npu_combine.py` imports triton at runtime and deliberately offers no fallback, which is
why the MoE suites under `tests/test_moe/` are red on `core`.

## Read the JSON even when the command exits 0

`unsupported` and `not_run` do not fail the exit code. A run where every device check was `not_run` looks exactly
like a clean run from the shell. The four statuses are `passed`, `failed` (including a run that raised),
`unsupported` (the tool refuses the configuration) and `not_run` (this machine cannot run it).

## Results you will see on this host that are not your model's

### A gated-delta-rule entry loses fifteen cells to `fla`, not to ColossalAI

`TritonAscendBackend.is_available()` returns the global `IS_NPU` rather than looking at the tensor it was handed,
so `fla` dispatches its Ascend kernel even to the float64 truth arm running on the CPU:

```text
LLVM ERROR: unsupported datatype for arith::TruncFOp to hfusion
  fla/ops/gated_delta_rule/chunk.py:283 l2norm_fwd -> fla/modules/norm/triton_ascend/l2norm.py:137
```

On each `qwen3_5` entry this takes `blank_control` and all fourteen `independent_impl` cells. The float64 fix
described above **moves this wall, it does not remove it**: on an unpatched checkout the same cells fail on the
float64 matmul instead. Verified by running the same cell both ways. Do not read such a cell as a numerics
disagreement — it never produced a number. `FLA_DISABLE_BACKEND_DISPATCH=1` is not a way around it: the generic
fallback is also Triton, and on this host the active Triton backend is the Ascend one.

### `resume` has two different shapes, and they are not the same problem

- **A couple of scalars, at ULP scale.** On a dense or MoE attention entry, 160 of 162 tensors are bit-identical
  and only `loss/2` and `loss/3` differ, by about `5e-10` under a rule that allows nothing. This reproduces on an
  unmodified checkout and is a zero-tolerance convention meeting ordinary reduction-order jitter.
- **Two hundred tensors, far above ULP scale.** On a gated-delta-rule entry, 208 of 324 can fail, the largest being
  `param/model.layers.0.linear_attn.A_log` at about `2e-04`. Before reporting a missing checkpoint field, run the
  same command twice on the same tree: the set of failing tensor *names* repeats exactly while most of the
  *magnitudes* change, which is nondeterminism rather than a field that was not saved. A missing field gives the
  same delta every time. These runs are single-board and use no collective communication, so HCCL is not involved.

### `data_parallel_tokens` is `not_run` unless the entry declares `NumericsSpec.token_loss`

It is the check for a loss normalized by valid tokens, so an entry whose loss is not token-weighted has nothing for
it to compare. That is the entry's gap, not the machine's.

### An fp16 cell can fail on the default loss scale alone

`NumericsSpec.fp16_loss_scale` is unset by default, which leaves `ddp_fp16` on torch's initial scale and
`gemini_fp16` on `GeminiPlugin`'s, both 65536. On this hardware that scale overflows the fp16 backward of the
Qwen3-MoE and Qwen3.5 entries, and the cell then fails for that reason and no other. Declaring a smaller one is
the fix, and both sides of the check use the declared value:

```python
numerics=NumericsSpec(
    # The default 65536 overflows the fp16 backward on a 910B2; both runs use this declared scale.
    fp16_loss_scale=1024.0,
)
```

Measured on a 910B2 at one commit with nothing but the scale changed:

| entry | cell | 65536 | 1024 |
| --- | --- | --- | --- |
| `transformers_qwen3_5_for_causal_lm` | `resume/gemini_fp16` | `RuntimeError: step 1: the fp16 loss scale changed, so the run is not reproducible` | passed, 325/325, max ratio 0.0 |
| `transformers_qwen3_5_for_causal_lm` | `data_parallel/gemini_fp16` | failed, 53 tensors with no gradient | passed, 52/52, max ratio 0.0399 |
| `transformers_qwen3_5_moe_for_causal_lm` | `data_parallel/gemini_fp16` | failed, 138 tensors with no gradient | passed, 69/69, max ratio 0.1511 |
| `transformers_qwen3_moe_for_causal_lm` | `data_parallel_tokens/gemini_fp16` | failed, 50 tensors with no gradient | passed, 25/25, max ratio 0.0 |

`gemma4` already declares `1024.0` for the same reason, with the note that the default overflows near the first
RMSNorm. Recognising it: a cell that reports no gradient at all, or reports that the loss scale changed, is this;
a cell that reports a ratio has produced numbers and is a different matter. The three entries in the table above
now declare the scale themselves, so running them today does not show these failures; you will meet this on an
entry that has not declared one yet.

What the scale does not fix is `independent_impl` under `ddp_fp16`. On `transformers_qwen3_moe_for_causal_lm`
that cell fails at either scale, and the three failures are the same three tensors with the same error to the
last digit, so the scale is not what they are about. All three are `param/*`, the weights after the step, with no
gradient among them, which places the disagreement in the optimizer step rather than in the backward (the numbers
below are from the run with no declared scale):

| tensor | allowed | error | ratio |
| --- | ---: | ---: | ---: |
| `param/model.layers.0.mlp.experts.down_proj` | 1.271e-06 | 3.641e-05 | 68.02 |
| `param/model.layers.0.mlp.experts.gate_up_proj` | 1.052e-05 | 5.266e-05 | 10.21 |
| `param/model.layers.1.self_attn.q_proj.weight` | 3.217e-05 | 6.169e-05 | 3.86 |

The cause is that `FP16TorchMixedPrecision` builds `torch.cuda.amp.GradScaler`, which a host without CUDA turns
into a disabled scaler: on this hardware Torch AMP runs fp16 with no loss scaling, no inf check and no step
skipping at all (issue #67). Read such a cell as a platform gap rather than as something your model did.

`gemini_fp16` used to fail the same way and no longer does. `HybridAdam` dropped the `div_scale` that
`GeminiOptimizer` hands it on this device, which left the compared gradients still carrying the loss scale;
upstream now applies it in the PyTorch fallback of `CPUAdam` and `HybridAdam` (ColossalAI #6600). With that fix
in the tree the cell passes 57 of 57 at either scale. Read the next section before attributing one to your model.

### An fp16 cell can fail here and pass on a GPU

`independent_impl` under `ddp_fp16` fails on a 910B2 while the same entry, same checks and same configurations
pass on an H20 from the same tree; `gemini_fp16` did too, until the `div_scale` fix above. Before attributing
such a cell to your model, run the GPU side — the NPU line runs cross-device references on request. State the
caveat when you do: the truth arm is on the CPU here and on the device there, so the two baselines are not
bit-identical.

## Submitting the report

The team directory is on the shared filesystem, one file per entry per run, named by the day and the commit.
`NPU` is this hardware's line number, as `benchmark/README.md` lists it:

```text
<shared-results-dir>/numerics/NPU/<entry>/<YYYYMMDD>-<commit8>.json
```

Run from a clean, pushed commit; the report records the commit and whether the tree was dirty. Create a new path
for each run, do not overwrite an earlier report, and do not loosen the judging rules to make one pass. `umask 002`
before copying so the group keeps write access. Attach failures to the corresponding issue rather than to the file.
