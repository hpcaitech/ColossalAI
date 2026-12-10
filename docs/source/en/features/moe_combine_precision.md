# MoE combine precision

`EPMoELayer` and its GPU and NPU dispatchers share the keyword-only
`combine_mode` option. This controls how routed expert outputs are weighted and
added on the source rank; it does not change ZeRO-2, grouped matmul, or optimizers.

| Mode | Arithmetic |
| --- | --- |
| `"fp32"` (default) | Keep the existing FP32 weighting and accumulation, then cast the final output to the expert-output dtype. |
| `"hf_eager"` | Use PyTorch multiplication type promotion, cast each weighted contribution to the expert-output dtype, and round each addition in that dtype. |

`hf_eager` visits each token's routes in stable ascending **global expert id**
order. Duplicate expert ids retain their original slot order. This defines a
deterministic duplicate-route contract; it does not promise bitwise agreement
with an HF `index_add` using repeated destination indices and atomic additions.
The existing `fp32` path remains unchanged.

## Direct layer usage

Select the same precision mode through the GPU (`backend="torch"`) or NPU
(`backend="npu"`) interface. In these examples, `ep_group` is an initialized
expert-parallel process group, including a singleton group for `EP=1`:

```python
import torch
from colossalai.moe import EPMoELayer

layer = EPMoELayer(
    num_experts=8, hidden_size=32, intermediate_size=16,
    ep_group=ep_group,
    device="npu", dtype=torch.bfloat16,
    backend="npu", combine_mode="hf_eager",
)
```

If supplying a custom dispatcher with an explicit `hf_eager` request, its
`combine_mode` attribute must also be `"hf_eager"`.

## Transformers v5 Qwen3-MoE policy

Without an override, the TF5 policy reads `model.config._experts_implementation`:
`None` or `"eager"` selects `hf_eager`; `"grouped_mm"` selects the existing
`fp32` strategy. The latter preserves the old strategy and does **not** promise
bitwise equivalence to HF grouped-mm arithmetic. Other implementations require
an explicit override rather than an inferred precision mode.

Use `ShardConfig.extra_kwargs["moe_combine_mode"]` to override this selection:

```python
from colossalai.shardformer import ShardConfig, ShardFormer

shard_config = ShardConfig(
    enable_tensor_parallelism=False,
    ep_group=ep_group,
    extra_kwargs={"moe_backend": "npu", "moe_combine_mode": "hf_eager"},
)
model, _ = ShardFormer(shard_config=shard_config).optimize(model)
```

Here `model` is the existing TF5 Qwen3-MoE model. Set the override to `"fp32"`
to retain the previous combine policy even when HF selects eager experts.

## NPU implementation and validation scope

The NPU `hf_eager` path restores unweighted routing slots using native token
unpermute, then runs a Triton-Ascend **fused forward**. Its backward uses native
PyTorch promoted multiplication and hidden-axis reduction for both expert-output
and routing-weight gradients. It supports first-order autograd; the backward is
not fused and higher-order differentiation is unsupported.

The validated stack is Triton-Ascend 3.6.0, torch_npu 2.13rc1, and Ascend 910B2.
Other software/device combinations have not been validated. The NPU path supports
`1 <= top_k <= 8` and BF16, FP16, or FP32 expert outputs and routing weights,
including FP32 routing weights with low-precision expert outputs. Inputs must
share one device; the dispatcher makes the internal combine tensors contiguous.
Optional Triton dependencies load lazily. Unsupported top-k, missing dependencies,
and compilation/runtime errors raise explicitly, with no eager fallback.

Validation covers the NPU numerical/autograd contract and the tested model path;
GPU execution and NPU expert parallelism with `EP > 1` remain unverified. This
feature alone establishes no full N2/L2, model-capacity, or performance claim.
