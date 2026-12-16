"""ShardFormer adapter for CloudRobo-WM's multi-stream DiT."""

from collections import OrderedDict

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from colossalai.multimodal.attention_plan import AttentionPlanCache
from colossalai.multimodal.cp import head_parallel_attention
from colossalai.shardformer.policies.base_policy import ModulePolicyDescription, Policy


class CloudRoboAttentionPolicy(Policy):
    """Replace the attention call shared by the mixed, HBridge and history paths.

    Caches compiled :class:`~colossalai.multimodal.attention_plan.PreparedAttentionPlan` instances across
    layers and recomputations via ``plan_cache``, and optionally shards attention heads across ``cp_group``
    without altering CloudRobo-WM's stateful history or HBridge token slicing.
    """

    def __init__(
        self,
        backend="auto",
        *,
        cp_group=None,
        max_cached_plans: int = 16,
        fast_bsh: bool = False,
    ):
        super().__init__()
        self.backend = backend
        self.cp_group = cp_group
        self.plan_cache = AttentionPlanCache(max_entries=max_cached_plans)
        self.execution_counts = {}
        self.fast_bsh = fast_bsh
        self._bsh_mask_cache = OrderedDict()
        self._max_bsh_masks = max_cached_plans

    def clear_plan_cache(self) -> None:
        self.plan_cache.clear()
        self._bsh_mask_cache.clear()

    def bsh_attention(self, q, k, v, num_heads, attention_mask=None):
        if q.device.type != "npu" or q.dtype not in (torch.bfloat16, torch.float16) or self.cp_group is not None:
            return None
        blocked = valid_bsh = None
        if attention_mask is not None:
            if attention_mask.dtype != torch.bool:
                raise TypeError("BSH attention requires a boolean visibility mask")
            key = (
                attention_mask.data_ptr(),
                attention_mask.storage_offset(),
                tuple(attention_mask.shape),
                tuple(attention_mask.stride()),
                attention_mask._version,
                attention_mask.device,
                q.shape[0] if attention_mask.ndim == 2 else None,
            )
            entry = self._bsh_mask_cache.get(key)
            if entry is None:
                mask = attention_mask.to(q.device)
                if mask.ndim == 2:
                    mask = mask.unsqueeze(0).unsqueeze(0).expand(q.shape[0], 1, -1, -1)
                elif mask.ndim == 3:
                    mask = mask.unsqueeze(1)
                elif mask.ndim != 4 or mask.shape[1] != 1:
                    return None
                if mask.shape[-1] != k.shape[1]:
                    raise ValueError("Attention mask key length does not match keys")
                valid = mask.any(-1, keepdim=True)
                has_empty = bool((~valid).any().item())
                if has_empty:
                    safe = mask | (~valid & (torch.arange(mask.shape[-1], device=q.device) == 0))
                    blocked = (~safe).contiguous()
                    valid_bsh = valid[:, 0].contiguous()
                else:
                    blocked = (~mask).contiguous()
                entry = (attention_mask, blocked, valid_bsh)
                self._bsh_mask_cache[key] = entry
                while len(self._bsh_mask_cache) > self._max_bsh_masks:
                    self._bsh_mask_cache.popitem(last=False)
            else:
                self._bsh_mask_cache.move_to_end(key)
            _, blocked, valid_bsh = entry
        import torch_npu

        result = torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            head_num=num_heads,
            input_layout="BSH",
            atten_mask=blocked,
            scale=(q.shape[-1] // num_heads) ** -0.5,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            sparse_mode=0,
        )[0]
        if valid_bsh is not None:
            result = torch.where(valid_bsh, result, 0)
        count_key = f"bsh_fast:empty={valid_bsh is not None}"
        self.execution_counts[count_key] = self.execution_counts.get(count_key, 0) + 1
        return result

    def config_sanity_check(self):
        config = self.shard_config
        if config.enable_tensor_parallelism or config.enable_sequence_parallelism or self.pipeline_stage_manager:
            raise NotImplementedError(
                "CloudRobo-WM uses data parallelism on ShardConfig; pass cp_group= to CloudRoboAttentionPolicy for head-parallel CP"
            )

    def preprocess(self):
        if not callable(getattr(self.model.mot, "_mixed_attention", None)) or self.model.mot.attn_mode != "sdpa":
            raise ValueError("CloudRobo-WM requires the explicit-mask MoT interface")
        if self.cp_group is not None and dist.is_initialized():
            cp_size = dist.get_world_size(self.cp_group)
            if self.model.mot.num_heads % cp_size != 0:
                raise ValueError(
                    f"CloudRobo-WM num_heads ({self.model.mot.num_heads}) must be divisible by cp_group size ({cp_size})"
                )
        return self.model

    def module_policy(self):
        backend = self.backend
        cp_group = self.cp_group
        plan_cache = self.plan_cache
        original_attention = type(self.model.mot)._mixed_attention

        def mixed_attention(mot, q_cat, k_cat, v_cat, attention_mask=None):
            # Retain CloudRobo's FP32 NPU reference path for the rare non-half activations.
            if backend == "auto" and q_cat.device.type == "npu" and q_cat.dtype == torch.float32:
                return original_attention(mot, q_cat, k_cat, v_cat, attention_mask)

            if (
                self.fast_bsh
                and cp_group is None
                and q_cat.device.type == "npu"
                and q_cat.dtype in (torch.bfloat16, torch.float16)
                and (attention_mask is None or attention_mask.ndim != 4 or attention_mask.shape[1] == 1)
            ):

                def attend_bsh(q, k, v):
                    return self.bsh_attention(q, k, v, mot.num_heads, attention_mask)

                if mot.mot_checkpoint_mixed_attn and mot.training and not mot.checkpoint_full_layers:
                    return checkpoint(attend_bsh, q_cat, k_cat, v_cat, use_reentrant=False)
                return attend_bsh(q_cat, k_cat, v_cat)

            plan = plan_cache.get_or_compile(attention_mask, device=q_cat.device, backend=backend)

            def _run_plan(q_bnsd, k_bnsd, v_bnsd, local_mask):
                if local_mask is not plan.dense_mask:
                    local_plan = plan_cache.get_or_compile(local_mask, device=q_bnsd.device, backend=backend)
                    key = local_plan.mode
                    self.execution_counts[key] = self.execution_counts.get(key, 0) + 1
                    return local_plan.execute(q_bnsd, k_bnsd, v_bnsd)
                key = plan.mode
                self.execution_counts[key] = self.execution_counts.get(key, 0) + 1
                return plan.execute(q_bnsd, k_bnsd, v_bnsd)

            def attend(q, k, v):
                q_bnsd, k_bnsd, v_bnsd = (
                    tensor.unflatten(-1, (mot.num_heads, mot.attn_head_dim)).transpose(1, 2) for tensor in (q, k, v)
                )
                out_bnsd = head_parallel_attention(
                    q_bnsd,
                    k_bnsd,
                    v_bnsd,
                    _run_plan,
                    attention_mask=plan.dense_mask,
                    process_group=cp_group,
                )
                return out_bnsd.transpose(1, 2).flatten(2)

            if mot.mot_checkpoint_mixed_attn and mot.training and not mot.checkpoint_full_layers:
                return checkpoint(attend, q_cat, k_cat, v_cat, use_reentrant=False)
            return attend(q_cat, k_cat, v_cat)

        return {type(self.model.mot): ModulePolicyDescription(method_replacement={"_mixed_attention": mixed_attention})}

    def postprocess(self):
        return self.model
