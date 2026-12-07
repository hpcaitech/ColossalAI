# NPU MoE handoff to Qwen3.5-MoE

## Source and receiving baseline

This integration starts from `JazyJiang/colossalai-npu` branch `npu/dev` at
`689bf16a5e217a0550dac7445f9b787e101d5244`. The migrated N2 implementation comes
from the validated integration snapshot
`e13dd935fd87b8af0bde699fcff206fb94cf82b2`, using scoped changes after
`d05bcf9abe1721d467656cf652a8f165263cd46a`. It is not a replacement of the
receiving repository with that older fork.

The receiving Qwen3.5/GDN, Gemma4, model registry, numerics, LowLevelZero master
checkpoint support and device CI remain in place. A subsequent supplement adds
the Gemini post-accumulate hook repair and its focused tests; other historical
experiment entries and the expanded evidence catalog remain outside this PR.

## Gemini gradient hook repair

The old pre-accumulate hook returned a placeholder whose storage had already
been released. A subsequent autograd copy/clone could read that invalid storage.
The repair registers a post-accumulate hook on each trainable leaf, passes its
valid `param.grad` to the existing chunk reduction, and clears `param.grad` in
`finally`. Chunk reduction, gradient offload and gradient accumulation retain
their existing implementation. The receiving parameter/buffer deduplication
and state-loading behavior are preserved.

`tests/test_zero/test_gemini/test_post_accumulate_grad.py` checks consecutive
backwards, contiguous/noncontiguous incoming gradients and cleanup on reducer
errors on CPU. Eight additional two-device cases cover BF16/FP16, synchronous/
asynchronous reduction and gradient accumulation, checking real gradient shards,
Adam state and master/working weights. CPU skips are not hardware validation.

## Components

- Shared `EPMoELayer`, NPU token dispatcher, grouped expert MLP and explicit
  first-order GMM input/weight backward.
- Shared combine precision selection and NPU `hf_eager` combine: fused
  Triton-Ascend forward, PyTorch first-order backward, no silent fallback.
- MoE ZeRO-2 whole-Parameter participation agreement and fixed reduction order.
  Stage 2 is no longer silently downgraded to stage 1. This implementation
  retains complete local gradients until backward ends before reducing them;
  it is not the Gemini per-parameter hook implementation.
- Existing TP2 expert slicing dependencies, checkpoint resume support and the
  frozen Qwen3-MoE experiment entries in `examples/language/qwen3_moe/npu_tp2`.
- Existing component, model, synchronization, optimizer and resume tests.

## Public expert interface

`EPMoELayer.forward(hidden_states, topk_idx, topk_weights)` returns a tensor with
the shape and working dtype of `hidden_states`. The caller owns Router/top-k
selection and routing-weight normalization. Routed expert parameters use
`gate_up_proj[E, 2I, H]` and `down_proj[E, H, I]`.

The layer default remains `backend="torch", combine_mode="fp32"`. The Qwen3-MoE
TF5 policy separately selects HF eager-compatible combine for an eager HF
configuration. Explicit custom Dispatcher/Experts instances override automatic
backend selection; check actual component types, not only the backend string.

NPU `hf_eager` supports first-order gradients and `1 <= top_k <= 8`. Its
Triton-Ascend dependency is loaded lazily. Missing Ascend backend, unsupported
inputs or compilation errors are errors, not permission to fall back silently.
See `moe_combine_precision.md` for dtype and arithmetic details.

The NPU acceptance environment used Torch 2.13, TorchNPU 2.13rc1,
Transformers 5.17.0 and Triton-Ascend 3.6.0 on Ascend 910B2. Installation of
ordinary Triton with only AMD/NVIDIA backends is insufficient. Preserve the
exact CANN/driver/container records from the experiment being reproduced;
version labels alone do not establish runtime compatibility. A working MoE
combine kernel does not establish compatibility of FLA/GDN kernels.

## N3 integration still required

This handoff deliberately retains the receiving Qwen3.5 policy and adapter.
They do not yet select the N2 NPU backend:

1. `policies/qwen3_5_moe.py` currently accepts only `fused_experts`. Add explicit
   validation and forwarding for `moe_backend` and `moe_combine_mode` in a
   subsequent N3 integration change.
2. `modeling/qwen3_5_moe.py` currently discards extra keyword arguments and
   installs `_TrialSelectedExperts`. Its NPU arm must select the shared NPU
   backend instead of supplying that Torch-only Experts override.
3. Continue replacing only `mlp.experts`. Preserve Router/output recording,
   auxiliary loss, `shared_expert`, `shared_expert_gate`, GDN, full attention
   and the visual tower behavior required by N3.
4. Keep original Parameter identities and explicitly verify optimizer grouping
   and gradient scaling. Do not copy EP-shard tags blindly into the replicated
   N3 adapter.
5. Start with TP=PP=EP=1, one device then two DP ranks. Keep singleton EP groups:
   in initialized distributed code, `ep_group=None` can resolve to WORLD and
   unintentionally partition experts across DP ranks.

The target N3 policy remains TP=1. Migrating N2's tested TP2 implementation does
not add Qwen3.5 tensor parallelism. Neither shared component needs a new public
interface specifically for Qwen3.5-MoE.

## Local verification and device gates

The existing CPU gate includes the migrated local contracts and component tests:

```bash
COLOSSAL_REPO="$PWD" COLOSSAL_RESULTS=/path/to/results \
  bash .github/scripts/ci/run_cpu_unit_tests.sh
```

Some contract tests load production definitions with explicit accelerator or
collective doubles. They validate selection and numerical/scheduling contracts,
not HCCL/NCCL or native NPU execution. The TP expert test includes a real two-rank
CPU Gloo comparison. Hardware-only tests must not be counted as passed when
skipped by a CPU gate.

The model regressions launch their own workers. Run with a validated device
environment, an explicitly allocated device set, and the documented opt-in
variables in these files (do not wrap their pytest invocation in torchrun):

- `tests/test_moe/test_qwen3_moe_torchddp.py`
- `tests/test_moe/test_npu_qwen3_moe_zero1.py`
- `tests/test_moe/test_npu_qwen3_moe_zero2.py`

For the N3 joint gate, first reproduce the N2 tiny case, then compare the N3
expert layer with fixed routes against HF eager. Capture outputs, input/router
weight/expert gradients and optimizer updates. Assert the actual shared layer,
NPU Dispatcher and NPU Experts types, and retain kernel execution evidence.
Then exercise both attention layer types, shared experts, bf16, checkpointing,
lazy init, checkpoint resume, DP1/DP2 and actual ZeRO-1/2 plus CPU offload.

## Evidence boundaries

Historical N2 evidence includes the HF combine fix, NPU/GPU L1 matrices and
Qwen3-30B real-weight training. The NPU TP2 run used a recorded implementation
snapshot; the GPU TP2 run used `e13dd935`. These are not claims that this new
integration commit has already passed device testing or that Qwen3.5-MoE has
passed N3-6/N3-7.

The 50-step recipes are frozen experiment entries, not a general SFT CLI. Their
losses decreased from first to last step but were not strictly monotonic. N2's
formal L2 decision and deterministic DP-versus-single-device accumulation gate
remain separate acceptance work. Final N3 device evidence must identify its own
commit, environment, model/data hashes, topology and exact command.
