"""Parameter-free N-stream Mixture-of-Transformers (MoT) layer driver with HBridge and Ulysses CP support.

Generalizes the Motus / OpenWAM ``TriSystemMoTDriver``, Cosmos 3 dual-tower attention, and CloudRobo-WM
HBridge schedule into a single zero-parameter orchestrator:
- Holds zero ``nn.Parameter``s so upstream ``model.state_dict()`` and pretrained checkpoints remain unchanged;
- Supports arbitrary ``K`` heterogeneous-width streams, optional cross-depth ``layer_index_map`` (e.g. EWAM
  mapping 28-layer VLM experts onto 30-layer video/action experts), per-layer ``SPLIT`` vs ``JOINT`` schedules,
  asymmetric cross-stream key transforms (Cosmos 3 ``k_norm_und_for_gen``), and Knowledge Insulation on
  read-only streams;
- Composes transparently with :class:`~colossalai.multimodal.cp.MultiStreamUlyssesContextParallel` and
  :class:`~colossalai.multimodal.attention_plan.AttentionPlanCache`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention_plan import AttentionPlanCache, VisibilitySpec, execute_disjoint_substreams
from .cp import MultiStreamShardMeta, MultiStreamUlyssesContextParallel
from .objectives import knowledge_insulation

__all__ = [
    "LayerCouplingMode",
    "LayerCouplingSchedule",
    "MoTLayerDriver",
    "MoTStreamSpec",
]


class LayerCouplingMode(Enum):
    """Per-layer coupling mode across MoT token streams."""

    JOINT = "joint"
    SPLIT = "split"


@dataclass(frozen=True)
class LayerCouplingSchedule:
    """Layer-by-layer coupling modes across ``num_layers`` MoT steps."""

    modes: Tuple[LayerCouplingMode, ...]

    def __post_init__(self) -> None:
        if not self.modes:
            raise ValueError("LayerCouplingSchedule requires at least one layer")
        object.__setattr__(self, "modes", tuple(LayerCouplingMode(m) for m in self.modes))

    @property
    def num_layers(self) -> int:
        return len(self.modes)

    def mode_at(self, layer_idx: int) -> LayerCouplingMode:
        return self.modes[layer_idx]

    @classmethod
    def all_joint(cls, num_layers: int) -> "LayerCouplingSchedule":
        return cls(tuple([LayerCouplingMode.JOINT] * int(num_layers)))

    @classmethod
    def hbridge(
        cls,
        num_layers: int,
        *,
        bottom_ratio: float = 0.25,
        top_ratio: float = 0.25,
    ) -> "LayerCouplingSchedule":
        """Outer ``bottom_ratio`` and ``top_ratio`` layers run ``SPLIT``; middle layers run ``JOINT``."""
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not (0.0 <= bottom_ratio <= 1.0 and 0.0 <= top_ratio <= 1.0 and bottom_ratio + top_ratio <= 1.0):
            raise ValueError(f"Invalid HBridge ratios: bottom={bottom_ratio}, top={top_ratio}")
        n_bottom = int(num_layers * bottom_ratio)
        n_top = int(num_layers * top_ratio)
        modes = [
            LayerCouplingMode.SPLIT if (idx < n_bottom or idx >= num_layers - n_top) else LayerCouplingMode.JOINT
            for idx in range(num_layers)
        ]
        return cls(tuple(modes))


@dataclass(frozen=True)
class MoTStreamSpec:
    """Metadata and hooks for one modality expert stream in :class:`MoTLayerDriver`.

    Args:
        name: Unique stream identifier (e.g. ``"video"``, ``"action"``, ``"understanding"``).
        expert: The upstream ``nn.Module`` owning this stream's blocks/projections.
        layer_index_map: Optional mapping from driver ``layer_idx`` to ``expert`` block index (for cross-depth
            pairing such as 28-layer Qwen3-VL paired with 30-layer Wan2.2).
        insulate_kv_in_joint: Detach this stream's K/V when read by *other* streams in ``JOINT`` layers
            (Knowledge Insulation) while keeping self-stream gradients intact.
        cross_key_transform: Optional callable ``(expert_block_idx, k_bshd) -> k_for_others_bshd`` applied when
            other streams read this stream's keys in ``JOINT`` layers (e.g. Cosmos 3 ``k_norm_und_for_gen``).
    """

    name: str
    expert: nn.Module
    layer_index_map: Optional[Tuple[int, ...]] = None
    insulate_kv_in_joint: bool = False
    cross_key_transform: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None

    def block_index(self, layer_idx: int) -> int:
        if self.layer_index_map is None:
            return layer_idx
        return int(self.layer_index_map[layer_idx])


class MoTLayerDriver:
    """Stateless, parameter-free driver executing ``pre_attn -> mixed/split attention -> post_attn`` across streams."""

    def __init__(
        self,
        streams: Sequence[MoTStreamSpec],
        schedule: LayerCouplingSchedule,
        *,
        pre_attn_fn: Callable[
            [MoTStreamSpec, int, torch.Tensor, Any], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]
        ],
        post_attn_fn: Callable[[MoTStreamSpec, int, torch.Tensor, Any, Any], torch.Tensor],
        backend: str = "auto",
        cp: Optional[MultiStreamUlyssesContextParallel] = None,
        plan_cache: Optional[AttentionPlanCache] = None,
        checkpoint_layers: bool = False,
        checkpoint_layer_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        if not streams:
            raise ValueError("MoTLayerDriver requires at least one MoTStreamSpec")
        names = [s.name for s in streams]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate stream names in MoTLayerDriver: {names}")
        for spec in streams:
            if spec.layer_index_map is not None and len(spec.layer_index_map) != schedule.num_layers:
                raise ValueError(
                    f"Stream {spec.name!r} layer_index_map length ({len(spec.layer_index_map)}) "
                    f"must equal schedule.num_layers ({schedule.num_layers})"
                )
        self.streams = tuple(streams)
        self.stream_names = tuple(names)
        self.schedule = schedule
        self.pre_attn_fn = pre_attn_fn
        self.post_attn_fn = post_attn_fn
        self.backend = backend
        self.cp = cp
        self.plan_cache = plan_cache if plan_cache is not None else AttentionPlanCache()
        self.checkpoint_layers = bool(checkpoint_layers)
        if checkpoint_layer_mask is not None and len(checkpoint_layer_mask) != schedule.num_layers:
            raise ValueError("checkpoint_layer_mask must have one entry per layer")
        self.checkpoint_layer_mask = (
            None if checkpoint_layer_mask is None else tuple(bool(v) for v in checkpoint_layer_mask)
        )

    def _run_attention(
        self,
        layer_idx: int,
        q_list_bshd: List[torch.Tensor],
        k_list_bshd: List[torch.Tensor],
        v_list_bshd: List[torch.Tensor],
        *,
        joint_mask: Optional[Union[torch.Tensor, VisibilitySpec]],
        split_masks: Optional[Sequence[Optional[torch.Tensor]]],
        shard_meta: Optional[MultiStreamShardMeta],
        scale: Optional[float],
        dropout_p: float,
    ) -> List[torch.Tensor]:
        has_special_cross_kv = any(s.insulate_kv_in_joint or s.cross_key_transform is not None for s in self.streams)
        mode = self.schedule.mode_at(layer_idx)

        # Exchange sequence shards -> trimmed full-sequence head shards in BNSD [B, H_local, S_m_real, D].
        if self.cp is not None and shard_meta is not None:
            q_bnsd, k_bnsd, v_bnsd = self.cp.exchange_qkv_to_head(q_list_bshd, k_list_bshd, v_list_bshd, shard_meta)
            k_cross_bnsd: Optional[List[torch.Tensor]] = None
            if mode is LayerCouplingMode.JOINT and has_special_cross_kv:
                k_cross_raw = []
                v_cross_raw = []
                for spec, k_m, v_m in zip(self.streams, k_list_bshd, v_list_bshd):
                    k_alt = (
                        spec.cross_key_transform(spec.block_index(layer_idx), k_m)
                        if spec.cross_key_transform is not None
                        else k_m
                    )
                    k_cross_raw.append(knowledge_insulation(k_alt, enabled=spec.insulate_kv_in_joint))
                    v_cross_raw.append(knowledge_insulation(v_m, enabled=spec.insulate_kv_in_joint))
                _, k_cross_bnsd, v_cross_bnsd = self.cp.exchange_qkv_to_head(
                    q_list_bshd, k_cross_raw, v_cross_raw, shard_meta
                )
            else:
                v_cross_bnsd = None
        else:
            q_bnsd = [q.transpose(1, 2).contiguous() for q in q_list_bshd]
            k_bnsd = [k.transpose(1, 2).contiguous() for k in k_list_bshd]
            v_bnsd = [v.transpose(1, 2).contiguous() for v in v_list_bshd]
            if mode is LayerCouplingMode.JOINT and has_special_cross_kv:
                k_cross_bnsd = []
                v_cross_bnsd = []
                for spec, k_m, v_m in zip(self.streams, k_list_bshd, v_list_bshd):
                    k_alt = (
                        spec.cross_key_transform(spec.block_index(layer_idx), k_m)
                        if spec.cross_key_transform is not None
                        else k_m
                    )
                    k_cross_bnsd.append(
                        knowledge_insulation(k_alt.transpose(1, 2).contiguous(), enabled=spec.insulate_kv_in_joint)
                    )
                    v_cross_bnsd.append(
                        knowledge_insulation(v_m.transpose(1, 2).contiguous(), enabled=spec.insulate_kv_in_joint)
                    )
            else:
                k_cross_bnsd = None
                v_cross_bnsd = None

        real_lengths = [q.size(2) for q in q_bnsd]
        q_cat = torch.cat(q_bnsd, dim=2)
        k_cat = torch.cat(k_bnsd, dim=2)
        v_cat = torch.cat(v_bnsd, dim=2)

        if mode is LayerCouplingMode.SPLIT:
            mixed_cat = execute_disjoint_substreams(
                q_cat,
                k_cat,
                v_cat,
                real_lengths,
                split_masks,
                backend=self.backend,
                plan_cache=self.plan_cache,
                scale=scale,
                dropout_p=dropout_p,
            )
            out_bnsd = list(mixed_cat.split(real_lengths, dim=2))
        elif not has_special_cross_kv:
            plan = self.plan_cache.get_or_compile(joint_mask, device=q_cat.device, backend=self.backend)
            mixed_cat = plan.execute(q_cat, k_cat, v_cat, scale=scale, dropout_p=dropout_p)
            out_bnsd = list(mixed_cat.split(real_lengths, dim=2))
        else:
            # Stream i reads its own raw K/V on segment i and transformed/insulated K/V on other segments.
            assert k_cross_bnsd is not None and v_cross_bnsd is not None
            dense_full = None
            if joint_mask is not None:
                dense_full = (
                    joint_mask.build_dense_mask(device=q_cat.device)
                    if isinstance(joint_mask, VisibilitySpec)
                    else joint_mask.to(device=q_cat.device)
                )
            out_bnsd = []
            q_offset = 0
            for idx, q_m in enumerate(q_bnsd):
                q_len = real_lengths[idx]
                k_for_i = torch.cat(
                    [k_bnsd[j] if j == idx else k_cross_bnsd[j] for j in range(len(self.streams))], dim=2
                )
                v_for_i = torch.cat(
                    [v_bnsd[j] if j == idx else v_cross_bnsd[j] for j in range(len(self.streams))], dim=2
                )
                row_mask = None
                if dense_full is not None:
                    row_mask = dense_full[..., q_offset : q_offset + q_len, :]
                plan_i = self.plan_cache.get_or_compile(row_mask, device=q_cat.device, backend=self.backend)
                out_bnsd.append(plan_i.execute(q_m, k_for_i, v_for_i, scale=scale, dropout_p=dropout_p))
                q_offset += q_len

        if self.cp is not None and shard_meta is not None:
            return self.cp.exchange_output_to_sequence(out_bnsd, shard_meta)
        return [o.transpose(1, 2).contiguous() for o in out_bnsd]

    def run(
        self,
        tokens_by_stream: Mapping[str, torch.Tensor],
        *,
        stream_payloads: Optional[Mapping[str, Any]] = None,
        joint_mask: Optional[Union[torch.Tensor, VisibilitySpec]] = None,
        split_masks: Optional[Sequence[Optional[torch.Tensor]]] = None,
        shard_meta: Optional[MultiStreamShardMeta] = None,
        auto_shard_and_gather: bool = True,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        training: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run all ``schedule.num_layers`` across the registered streams."""
        missing = [name for name in self.stream_names if name not in tokens_by_stream]
        if missing:
            raise ValueError(f"Missing token streams for MoTLayerDriver: {missing}")

        payloads = dict(stream_payloads or {})
        did_shard = False
        if self.cp is not None and shard_meta is None and auto_shard_and_gather:
            states, shard_meta = self.cp.shard_streams(tokens_by_stream, stream_order=self.stream_names)
            did_shard = True
        else:
            states = {name: tokens_by_stream[name] for name in self.stream_names}

        def _run_one_layer(layer_idx: int, *ordered_tensors: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            q_list, k_list, v_list, residuals = [], [], [], []
            for spec, x_m in zip(self.streams, ordered_tensors):
                blk_idx = spec.block_index(layer_idx)
                q_m, k_m, v_m, res_m = self.pre_attn_fn(spec, blk_idx, x_m, payloads.get(spec.name))
                q_list.append(q_m)
                k_list.append(k_m)
                v_list.append(v_m)
                residuals.append(res_m)

            attn_outs = self._run_attention(
                layer_idx,
                q_list,
                k_list,
                v_list,
                joint_mask=joint_mask,
                split_masks=split_masks,
                shard_meta=shard_meta,
                scale=scale,
                dropout_p=dropout_p,
            )
            updated = []
            for spec, out_m, res_m in zip(self.streams, attn_outs, residuals):
                blk_idx = spec.block_index(layer_idx)
                updated.append(self.post_attn_fn(spec, blk_idx, out_m, res_m, payloads.get(spec.name)))
            return tuple(updated)

        ordered = tuple(states[name] for name in self.stream_names)
        for layer_idx in range(self.schedule.num_layers):
            use_ckpt = (
                self.checkpoint_layers if self.checkpoint_layer_mask is None else self.checkpoint_layer_mask[layer_idx]
            )
            if use_ckpt and training and torch.is_grad_enabled():
                ordered = checkpoint(_run_one_layer, layer_idx, *ordered, use_reentrant=False)
            else:
                ordered = _run_one_layer(layer_idx, *ordered)

        final_states = {name: tensor for name, tensor in zip(self.stream_names, ordered)}
        if did_shard and self.cp is not None and shard_meta is not None:
            return self.cp.gather_streams(final_states, shard_meta)
        return final_states
