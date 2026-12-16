# MoE Combine 精度

`EPMoELayer` 及其 GPU 和 NPU dispatcher 共用仅限关键字参数的 `combine_mode` 选项。该选项控制路由专家的输出如何在源 rank 上加权和相加；它不改变 ZeRO-2、分组矩阵乘法或优化器。

| 模式 | 算术方式 |
| --- | --- |
| `"fp32"`（默认） | 保持现有的 FP32 加权和累加，然后将最终输出转换为专家输出的数据类型。 |
| `"hf_eager"` | 使用 PyTorch 乘法类型提升，将每个加权贡献转换为专家输出的数据类型，并在该类型下对每次加法进行舍入。 |

`hf_eager` 按**全局专家 ID**稳定升序访问每个 token 的路由。重复的专家 ID 保持其原有 slot 顺序。这定义了确定性的重复路由约定，但不保证与使用重复目标索引和原子加法的 HF `index_add` 按位一致。现有的 `fp32` 路径保持不变。

## 直接使用层接口

通过 GPU（`backend="torch"`）或 NPU（`backend="npu"`）接口选择相同的精度模式。在以下示例中，`ep_group` 是已初始化的专家并行进程组；`EP=1` 时也使用单成员组：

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

如果在显式请求 `hf_eager` 时提供自定义 dispatcher，其 `combine_mode` 属性也必须为 `"hf_eager"`。

## Transformers v5 Qwen3-MoE 策略

未覆盖时，TF5 策略读取 `model.config._experts_implementation`：`None` 或 `"eager"` 选择 `hf_eager`；`"grouped_mm"` 选择现有的 `fp32` 策略。后者保留旧策略，**不**保证与 HF grouped-mm 算术按位一致。其他实现必须显式覆盖，而非推断精度模式。

使用 `ShardConfig.extra_kwargs["moe_combine_mode"]` 覆盖这一选择：

```python
from colossalai.shardformer import ShardConfig, ShardFormer

shard_config = ShardConfig(
    enable_tensor_parallelism=False,
    ep_group=ep_group,
    extra_kwargs={"moe_backend": "npu", "moe_combine_mode": "hf_eager"},
)
model, _ = ShardFormer(shard_config=shard_config).optimize(model)
```

这里的 `model` 是现有的 TF5 Qwen3-MoE 模型。将覆盖值设为 `"fp32"`，即可在 HF 选择 eager experts 时保留之前的 combine 策略。

## NPU 实现与验证范围

NPU 的 `hf_eager` 路径使用原生 token unpermute 恢复未加权的路由 slot，然后运行 Triton-Ascend **融合前向**。反向传播使用原生 PyTorch 类型提升乘法和隐藏维度归约，计算专家输出及路由权重的梯度。它支持一阶自动求导；反向传播未融合，且不支持高阶求导。

已验证的环境为 Triton-Ascend 3.6.0、torch_npu 2.13rc1 和 Ascend 910B2。其他软件和设备组合尚未验证。NPU 路径支持 `1 <= top_k <= 8`，专家输出和路由权重支持 BF16、FP16 或 FP32，包括低精度专家输出搭配 FP32 路由权重。输入必须位于同一设备；dispatcher 会使内部 combine 张量连续。可选 Triton 依赖采用延迟加载。不支持的 top-k、缺少依赖或编译及运行时错误都会显式报错，不会静默回退到 eager。

验证范围包括 NPU 数值与自动求导约定以及已测试的模型路径；GPU 执行和 `EP > 1` 的 NPU 专家并行仍未验证。此功能本身不能证明完整 N2/L2、模型容量或性能方面的结论。
