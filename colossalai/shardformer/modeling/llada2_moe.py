"""HF5 checkpoint metadata and optional expert parallelism for LLaDA2.1/2.2."""

import sys
from copy import copy
from functools import lru_cache

import torch
import torch.distributed as dist
from torch import nn

from colossalai.lazy import LazyTensor

__all__ = ["get_llada2_model_class", "convert_llada2_moe", "export_llada2_moe"]


class _LLaDA2SparseBlock(nn.Module):
    """Keep the native group/block router and always-on experts on each rank."""

    def __init__(self, block, ep_group, grouped_mm, local_only=False):
        # The default HF adapter does not need the expert backends.
        from colossalai.moe import EPMoELayer, GroupedMMExperts, NCCLAllToAllDispatcher, ReferenceExperts

        super().__init__()
        self.gate = block.gate
        self.shared_experts = getattr(block, "shared_experts", None)
        first = block.experts[0]
        weight = first.gate_proj.weight
        num_experts = len(block.experts)
        backend = GroupedMMExperts if grouped_mm else ReferenceExperts
        # Preserve the two independent BF16 rounding points in the official backward:
        # separate gate/up projections and a reduction across the token's top-k slots.
        self.experts = EPMoELayer(
            num_experts,
            first.hidden_size,
            first.intermediate_size,
            ep_group=ep_group,
            dispatcher=NCCLAllToAllDispatcher(num_experts, ep_group, local_only=local_only, reduce_grad_by_slot=True),
            act_fn=first.act_fn,
            experts=backend(split_gate_up=True),
            device=weight.device,
            dtype=weight.dtype,
        )
        # Indexing a LazyTensor materializes it immediately. Record whole-tensor
        # copies instead, only for the replicated lazy model.
        with torch.no_grad():
            if local_only and isinstance(weight, LazyTensor):
                self.experts.gate_up_proj.copy_(
                    torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in block.experts])
                )
                self.experts.down_proj.copy_(torch.stack([e.down_proj.weight for e in block.experts]))
            else:
                # Avoid allocating a full fused checkpoint on every EP rank.
                for local, index in enumerate(self.experts.local_expert_range):
                    expert = block.experts[index]
                    gate, up = self.experts.gate_up_proj[local].chunk(2)
                    gate.copy_(expert.gate_proj.weight)
                    up.copy_(expert.up_proj.weight)
                    self.experts.down_proj[local].copy_(expert.down_proj.weight)
        self.experts.requires_grad_(weight.requires_grad)
        self.train(block.training)

    def forward(self, hidden_states):
        """Return the combined output and the native router diagnostics."""
        indices, weights, logits = self.gate(hidden_states)
        output = self.experts(hidden_states, indices, weights)
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)
        shape = (*hidden_states.shape[:-1], -1)
        return output, (logits.view(shape), indices.view(shape))


def convert_llada2_moe(model, *, ep_group=None, grouped_mm=True, local_only=False):
    """Convert LLaDA2.1/2.2 routed experts in place before optimizer creation.

    Load the HF checkpoint first. The converted model stores fused expert parameters
    in ColossalAI format. For expert parallelism pass an explicit EP group and
    average replicated gradients separately. For pure data parallelism select
    local_only=True to keep all experts on each rank as ordinary DP parameters.
    This also supports lazy random initialization inside LazyInitContext for local experts.
    Reload these replicated checkpoints with the same HF5 adapter class.
    Use grouped_mm=False for the CPU/FP32 oracle.
    """
    if not local_only and dist.is_initialized() and dist.get_world_size() > 1 and ep_group is None:
        raise ValueError("Pass an explicit ep_group to avoid sharding across unrelated ranks")
    _replace_experts(model, ep_group, grouped_mm, local_only)
    if local_only:
        # The caller may reuse the original config to construct a native HF reference.
        model.config = copy(model.config)
        model.config.colossalai_local_experts = "grouped_mm" if grouped_mm else "reference"
    return model


def _replace_experts(model, ep_group, grouped_mm, local_only, *, loading=False):
    blocks = [layer for layer in model.model.layers if type(layer.mlp).__name__ == "LLaDA2MoeSparseMoeBlock"]
    if not blocks:
        raise ValueError("Expected unconverted LLaDA2 sparse blocks")
    # Validate all layers before replacing any of them.
    for layer in blocks:
        experts = layer.mlp.experts
        if not loading and any(
            p.is_meta and not (local_only and isinstance(p, LazyTensor)) for p in experts.parameters()
        ):
            raise ValueError("Load LLaDA2 expert weights before conversion")
        if len({p.requires_grad for p in experts.parameters()}) != 1:
            raise ValueError("Cannot fuse partially frozen LLaDA2 experts")
    for layer in blocks:
        layer.mlp = _LLaDA2SparseBlock(layer.mlp, ep_group, grouped_mm, local_only)


def export_llada2_moe(model, save_directory, *, state_dict=None, **kwargs):
    """Save the original HF per-expert layout from a converted, unwrapped LLaDA2 model.

    Call once on the writer rank. For sharded training, supply an already gathered
    full state dict. This function performs no collectives and exports no optimizer state.
    Load the result with the pinned HF5 adapter and eager attention.
    """
    state = dict(model.state_dict() if state_dict is None else state_dict)
    blocks = [(name, block) for name, block in model.named_modules() if isinstance(block, _LLaDA2SparseBlock)]
    if not blocks:
        raise ValueError("Expected converted LLaDA2 sparse blocks")
    for name, block in blocks:
        prefix = f"{name}.experts"
        fused = state.pop(f"{prefix}.gate_up_proj")
        down = state.pop(f"{prefix}.down_proj")
        experts = block.experts
        n, h, i = experts.num_experts, experts.hidden_size, experts.intermediate_size
        if fused.shape != (n, 2 * i, h) or down.shape != (n, h, i):
            raise ValueError(f"Expected full expert weights at {prefix}. Gather all shards before exporting.")
        for index in range(n):
            gate, up = fused[index].chunk(2)
            state[f"{prefix}.{index}.gate_proj.weight"] = gate
            state[f"{prefix}.{index}.up_proj.weight"] = up
            state[f"{prefix}.{index}.down_proj.weight"] = down[index]

    config = copy(model.config)
    if hasattr(config, "colossalai_local_experts"):
        del config.colossalai_local_experts
    # Validate all keys and shapes without initializing a second model's worth of weights.
    with torch.device("meta"):
        native = type(model)(config)
    native.load_state_dict(state, strict=True, assign=True)
    native.save_pretrained(save_directory, **kwargs)


@lru_cache(maxsize=None)
def get_llada2_model_class(original_class):
    """Adapt an already trusted LLaDA2MoeModelLM class for HF5 save/load.

    The MoE, attention and same-position loss implementations are inherited.
    Save/load uses the returned class again, not AutoModel's original class.
    """
    module = sys.modules[original_class.__module__]
    if original_class is not getattr(module, "LLaDA2MoeModelLM", None):
        raise TypeError("Pass the official remote-code LLaDA2MoeModelLM class")

    class LLaDA2MoeModelLM(original_class):
        _auto_class = None
        _tied_weights_keys = {"lm_head.weight": "model.word_embeddings.weight"}

        def __init__(self, config):
            from transformers import __version__

            if __version__ != "5.17.0":
                raise NotImplementedError("LLaDA2 compatibility is validated on transformers==5.17.0")
            super().__init__(config)
            # from_pretrained constructs on meta first. Match the saved parameter
            # layout before HF matches names and materializes checkpoint tensors.
            backend = getattr(config, "colossalai_local_experts", None)
            if backend is not None:
                if backend not in ("grouped_mm", "reference"):
                    raise ValueError(f"Unknown LLaDA2 local expert backend: {backend!r}")
                _replace_experts(self, None, backend == "grouped_mm", local_only=True, loading=True)

    LLaDA2MoeModelLM.__qualname__ = "LLaDA2MoeModelLM"
    return LLaDA2MoeModelLM
