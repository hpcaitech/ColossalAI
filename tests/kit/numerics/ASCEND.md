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

## Your entry needs a NumericsSpec

```python
ModelAttribute(numerics=NumericsSpec())
```

Without it the tool stops with `<entry> has no NumericsSpec`. A spec with no arguments is enough for a dense
causal LM. Declare `routers=Routers(select=..., top_k=...)` for a MoE entry, so routing is recorded and the
report can say which experts the first forward used.

Check which name actually carries it before running: a family often registers several entries and only one has
the spec.

```bash
python - <<'PY'
from tests.kit.model_zoo import model_zoo
for name in sorted(model_zoo):
    attribute = model_zoo[name][4]
    if attribute is not None and getattr(attribute, "numerics", None) is not None:
        print(name)
PY
```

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

Two boards, not one: the `data_parallel` and `data_parallel_tokens` checks need two, and with one board they are
reported `not_run`, which is partial L2 coverage rather than a pass. A full default run of a tiny dense entry
over five configurations and all five checks takes about twenty minutes on two boards, and it holds the lock for
all of it, so run it when the host is quiet or split it by `--configs`.

If a configuration pulls in the NPU MoE backend, it needs the FLA image (`gdn`) rather than `core`:
`colossalai/moe/_npu_combine.py` imports triton at runtime and deliberately offers no fallback. The MoE test
suites under `tests/test_moe/` are red on `core` for exactly this reason.

## Read the JSON even when the command exits 0

`unsupported` and `not_run` do not fail the exit code. A run where every device check was `not_run` looks exactly
like a clean run from the shell. The four statuses are `passed`, `failed` (including a run that raised),
`unsupported` (the tool refuses the configuration) and `not_run` (this machine cannot run it).

## Two results you will see on this host that are not yours

- **`resume` fails with one differing scalar.** 161 of 162 tensors are bit-identical and `loss/2` differs by about
  `4.7e-10` under a rule that allows nothing. This reproduces on an unmodified checkout and is not caused by the
  entry under test.
- **`data_parallel_tokens` is `not_run` unless the entry declares `NumericsSpec.token_loss`.** It is the check for
  a loss normalized by valid tokens, so an entry whose loss is not token-weighted has nothing for it to compare.

## Submitting the report

The team directory is on the shared filesystem, one file per entry per run, named by the day and the commit:

```text
/mnt/beegfs/ColossalAI/shared-results/numerics/<line>/<entry>/<YYYYMMDD>-<commit8>.json
```

Run from a clean, pushed commit; the report records the commit and whether the tree was dirty. Create a new path
for each run, do not overwrite an earlier report, and do not loosen the judging rules to make one pass. `umask 002`
before copying so the group keeps write access. Attach failures to the corresponding issue rather than to the file.
