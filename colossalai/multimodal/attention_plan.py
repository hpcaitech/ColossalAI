"""Visibility IR and step-cached PreparedAttentionPlan built strictly atop ColoAttention backends.

Eliminates two bottlenecks in multimodal, video-diffusion and MoT world-action training without modifying
ColossalAI's shared attention kernel registry:
1. Contiguous query segments that attend to the exact same key-segment union are merged before lowering to
   ``ColoAttention.attention_varlen``, and specs whose K/V concatenation ratio exceeds ``max_kv_duplication``
   compile once into a cached boolean mask instead of multiplying K/V memory traffic.
2. Batch-specific masks (such as CloudRobo-WM HBridge/history visibility) are normalized and cached once per
   unique tensor version per step via :class:`AttentionPlanCache`, reusing the prepared tensor across all
   layers and activation-checkpoint recomputations.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple, Union

import torch

from colossalai.shardformer.layer.attn import ColoAttention
from colossalai.shardformer.layer.segmented_attn import PackedAttentionLayout, SegmentMaskSpec
from colossalai.shardformer.layer.segmented_attn import SegmentRule as LegacySegmentRule

__all__ = [
    "AttentionPlanCache",
    "PreparedAttentionPlan",
    "VisibilityRule",
    "VisibilitySpec",
    "compile_attention_plan",
    "execute_disjoint_substreams",
]


class VisibilityRule(Enum):
    """Visibility relation from one query segment ``i`` to one key/value segment ``j``."""

    FULL = "full"
    CAUSAL = "causal"
    BLOCK_CAUSAL = "block_causal"
    NOISY_ISOLATED = "noisy_isolated"
    NONE = "none"


@dataclass(frozen=True)
class VisibilitySpec:
    """Rectangular segment-level visibility specification ``q_lengths x kv_lengths``.

    Supports asymmetric query/key segment counts (e.g. ``[current_video, action]`` queries attending to
    ``[current_video, action, history]`` keys), frame/chunk ``BLOCK_CAUSAL`` windows, and ``[noisy, clean]``
    staircase block-diffusion isolation via ``NOISY_ISOLATED``.
    """

    q_lengths: Tuple[int, ...]
    kv_lengths: Tuple[int, ...]
    rules: Tuple[Tuple[VisibilityRule, ...], ...]
    block_size: Optional[int] = None

    def __post_init__(self) -> None:
        q_lens = tuple(int(x) for x in self.q_lengths)
        kv_lens = tuple(int(x) for x in self.kv_lengths)
        if not q_lens or not kv_lens:
            raise ValueError("VisibilitySpec requires nonempty q_lengths and kv_lengths")
        if any(x <= 0 for x in q_lens) or any(x <= 0 for x in kv_lens):
            raise ValueError(f"Segment lengths must be positive, got q={q_lens}, kv={kv_lens}")
        matrix = tuple(tuple(VisibilityRule(cell) for cell in row) for row in self.rules)
        if len(matrix) != len(q_lens) or any(len(row) != len(kv_lens) for row in matrix):
            raise ValueError(
                f"rules must have shape ({len(q_lens)}, {len(kv_lens)}), got "
                f"{len(matrix)} rows of widths {[len(r) for r in matrix]}"
            )
        for i, row in enumerate(matrix):
            if all(cell is VisibilityRule.NONE for cell in row):
                raise ValueError(f"Query segment {i} has VisibilityRule.NONE against all key segments")
            for j, cell in enumerate(row):
                if cell in (VisibilityRule.BLOCK_CAUSAL, VisibilityRule.NOISY_ISOLATED) and (
                    self.block_size is None or int(self.block_size) <= 0
                ):
                    raise ValueError(f"{cell.value} at ({i}, {j}) requires a positive block_size")
        object.__setattr__(self, "q_lengths", q_lens)
        object.__setattr__(self, "kv_lengths", kv_lens)
        object.__setattr__(self, "rules", matrix)
        if self.block_size is not None:
            object.__setattr__(self, "block_size", int(self.block_size))

    @property
    def total_q(self) -> int:
        return sum(self.q_lengths)

    @property
    def total_kv(self) -> int:
        return sum(self.kv_lengths)

    @classmethod
    def from_segment_spec(cls, spec: SegmentMaskSpec) -> "VisibilitySpec":
        mapping = {
            LegacySegmentRule.FULL: VisibilityRule.FULL,
            LegacySegmentRule.CAUSAL: VisibilityRule.CAUSAL,
            LegacySegmentRule.NONE: VisibilityRule.NONE,
        }
        lengths = tuple(spec.segment_lengths)
        rules = tuple(tuple(mapping[cell] for cell in row) for row in spec.rules)
        return cls(q_lengths=lengths, kv_lengths=lengths, rules=rules)

    @classmethod
    def block_diffusion_staircase(cls, sequence_length: int, block_size: int) -> "VisibilitySpec":
        """Build the ``[noisy_seq, clean_seq]`` staircase spec used by LLaDA2 / dFactory / BAGEL."""
        if sequence_length <= 0 or block_size <= 0:
            raise ValueError("sequence_length and block_size must be positive")
        return cls(
            q_lengths=(sequence_length, sequence_length),
            kv_lengths=(sequence_length, sequence_length),
            rules=(
                (VisibilityRule.NOISY_ISOLATED, VisibilityRule.NOISY_ISOLATED),
                (VisibilityRule.NONE, VisibilityRule.BLOCK_CAUSAL),
            ),
            block_size=block_size,
        )

    def build_dense_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Materialize the exact ``[total_q, total_kv]`` boolean visibility matrix (``True`` = allowed)."""
        mask = torch.zeros((self.total_q, self.total_kv), dtype=torch.bool, device=device)
        q_offsets = [0]
        for length in self.q_lengths[:-1]:
            q_offsets.append(q_offsets[-1] + length)
        kv_offsets = [0]
        for length in self.kv_lengths[:-1]:
            kv_offsets.append(kv_offsets[-1] + length)

        for i, q_len in enumerate(self.q_lengths):
            q0 = q_offsets[i]
            for j, kv_len in enumerate(self.kv_lengths):
                rule = self.rules[i][j]
                if rule is VisibilityRule.NONE:
                    continue
                k0 = kv_offsets[j]
                if rule is VisibilityRule.FULL:
                    block = torch.ones((q_len, kv_len), dtype=torch.bool, device=device)
                elif rule is VisibilityRule.CAUSAL:
                    q_idx = torch.arange(q_len, device=device)[:, None]
                    k_idx = torch.arange(kv_len, device=device)[None, :]
                    block = k_idx <= q_idx
                elif rule is VisibilityRule.BLOCK_CAUSAL:
                    assert self.block_size is not None
                    q_blk = torch.arange(q_len, device=device)[:, None] // self.block_size
                    k_blk = torch.arange(kv_len, device=device)[None, :] // self.block_size
                    block = k_blk <= q_blk
                elif rule is VisibilityRule.NOISY_ISOLATED:
                    assert self.block_size is not None
                    q_blk = torch.arange(q_len, device=device)[:, None] // self.block_size
                    k_blk = torch.arange(kv_len, device=device)[None, :] // self.block_size
                    # Diagonal (noisy->noisy): same block only; off-diagonal (noisy->clean): strictly earlier blocks.
                    block = (k_blk == q_blk) if i == j else (k_blk < q_blk)
                else:
                    raise ValueError(f"Unsupported VisibilityRule: {rule!r}")
                mask[q0 : q0 + q_len, k0 : k0 + kv_len] = block
        return mask


@dataclass(frozen=True)
class _MergedSegmentGroup:
    """Contiguous query slice ``[q_start:q_end]`` sharing one visible key-segment tuple and causal flag."""

    q_start: int
    q_end: int
    kv_slices: Tuple[Tuple[int, int], ...]
    is_causal: bool

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start

    @property
    def kv_len(self) -> int:
        return sum(end - start for start, end in self.kv_slices)


@dataclass(frozen=True)
class PreparedAttentionPlan:
    """Compiled attention execution plan reusable across all Transformer/MoT layers in a step."""

    mode: str  # "full_zero_copy" | "causal_zero_copy" | "varlen_merged" | "dense_mask"
    backend: str = "auto"
    merged_groups: Tuple[_MergedSegmentGroup, ...] = ()
    dense_mask: Optional[torch.Tensor] = None
    kv_duplication_ratio: float = 1.0

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        """Execute attention on ``BNSD`` tensors ``[B, H, S, D]`` returning ``[B, H, Sq, D]``."""
        if self.mode == "full_zero_copy":
            return ColoAttention.attention(
                q, k, v, attention_mask=None, backend=self.backend, is_causal=False, scale=scale, dropout_p=dropout_p
            )
        if self.mode == "causal_zero_copy":
            return ColoAttention.attention(
                q,
                k,
                v,
                attention_mask=None,
                backend=self.backend,
                is_causal=True,
                scale=scale,
                dropout_p=dropout_p,
            )
        if self.mode == "dense_mask":
            return ColoAttention.attention(
                q,
                k,
                v,
                attention_mask=self.dense_mask,
                backend=self.backend,
                is_causal=False,
                scale=scale,
                dropout_p=dropout_p,
            )
        if self.mode != "varlen_merged":
            raise ValueError(f"Unknown PreparedAttentionPlan mode: {self.mode!r}")

        batch = q.shape[0]
        total_q = q.shape[2]
        out = torch.empty_like(q)

        def _pack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.transpose(1, 2).flatten(0, 1)

        for causal_flag in (True, False):
            groups = [g for g in self.merged_groups if g.is_causal == causal_flag]
            if not groups:
                continue
            qs, ks, vs = [], [], []
            q_lengths: List[int] = []
            kv_lengths: List[int] = []
            for grp in groups:
                qs.append(_pack(q[:, :, grp.q_start : grp.q_end, :]))
                if len(grp.kv_slices) == 1:
                    s0, s1 = grp.kv_slices[0]
                    k_vis = k[:, :, s0:s1, :]
                    v_vis = v[:, :, s0:s1, :]
                else:
                    k_vis = torch.cat([k[:, :, s0:s1, :] for s0, s1 in grp.kv_slices], dim=2)
                    v_vis = torch.cat([v[:, :, s0:s1, :] for s0, s1 in grp.kv_slices], dim=2)
                ks.append(_pack(k_vis))
                vs.append(_pack(v_vis))
                q_lengths.extend([grp.q_len] * batch)
                kv_lengths.extend([grp.kv_len] * batch)

            layout = PackedAttentionLayout.from_lengths(q_lengths, kv_lengths)
            merged_out = layout.attention(
                torch.cat(qs, dim=0),
                torch.cat(ks, dim=0),
                torch.cat(vs, dim=0),
                backend=self.backend,
                is_causal=causal_flag,
                scale=scale,
                dropout_p=dropout_p,
            )
            splits = merged_out.split([batch * grp.q_len for grp in groups], dim=0)
            for grp, chunk in zip(groups, splits):
                out[:, :, grp.q_start : grp.q_end, :] = chunk.unflatten(0, (batch, grp.q_len)).transpose(1, 2)

        assert out.shape[2] == total_q
        return out


def _merge_contiguous_kv_slices(slices: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    if not slices:
        return ()
    merged = [slices[0]]
    for start, end in slices[1:]:
        prev_start, prev_end = merged[-1]
        if start == prev_end:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return tuple(merged)


def compile_attention_plan(
    mask_or_spec: Union[None, torch.Tensor, SegmentMaskSpec, VisibilitySpec],
    *,
    device: torch.device,
    backend: str = "auto",
    max_kv_duplication: float = 1.5,
) -> PreparedAttentionPlan:
    """Compile a visibility spec or boolean mask into a reusable :class:`PreparedAttentionPlan`."""
    if mask_or_spec is None:
        return PreparedAttentionPlan(
            mode="full_zero_copy",
            backend=backend,
            kv_duplication_ratio=0.0,
        )

    if isinstance(mask_or_spec, SegmentMaskSpec):
        mask_or_spec = VisibilitySpec.from_segment_spec(mask_or_spec)

    if isinstance(mask_or_spec, VisibilitySpec):
        spec = mask_or_spec
        if all(cell is VisibilityRule.FULL for row in spec.rules for cell in row):
            return PreparedAttentionPlan(
                mode="full_zero_copy",
                backend=backend,
                kv_duplication_ratio=0.0,
            )
        if len(spec.q_lengths) == 1 and len(spec.kv_lengths) == 1 and spec.rules[0][0] is VisibilityRule.CAUSAL:
            if spec.q_lengths[0] == spec.kv_lengths[0]:
                return PreparedAttentionPlan(
                    mode="causal_zero_copy",
                    backend=backend,
                    kv_duplication_ratio=0.0,
                )
        kv_bounds: List[Tuple[int, int]] = []
        cursor = 0
        for length in spec.kv_lengths:
            kv_bounds.append((cursor, cursor + length))
            cursor += length

        q_cursor = 0
        raw_groups: List[_MergedSegmentGroup] = []
        eligible = True
        for i, q_len in enumerate(spec.q_lengths):
            row = spec.rules[i]
            non_none = [(j, cell) for j, cell in enumerate(row) if cell is not VisibilityRule.NONE]
            if all(cell is VisibilityRule.FULL for _, cell in non_none):
                kv_slices = _merge_contiguous_kv_slices([kv_bounds[j] for j, _ in non_none])
                raw_groups.append(
                    _MergedSegmentGroup(q_start=q_cursor, q_end=q_cursor + q_len, kv_slices=kv_slices, is_causal=False)
                )
            elif len(non_none) == 1 and non_none[0][1] is VisibilityRule.CAUSAL:
                j = non_none[0][0]
                if spec.kv_lengths[j] != q_len:
                    eligible = False
                    break
                raw_groups.append(
                    _MergedSegmentGroup(
                        q_start=q_cursor, q_end=q_cursor + q_len, kv_slices=(kv_bounds[j],), is_causal=True
                    )
                )
            else:
                eligible = False
                break
            q_cursor += q_len

        if eligible and raw_groups:
            # Merge adjacent non-causal query groups that read the exact same visible K/V slices.
            deduped: List[_MergedSegmentGroup] = [raw_groups[0]]
            for grp in raw_groups[1:]:
                prev = deduped[-1]
                if (
                    not prev.is_causal
                    and not grp.is_causal
                    and prev.kv_slices == grp.kv_slices
                    and prev.q_end == grp.q_start
                ):
                    deduped[-1] = _MergedSegmentGroup(
                        q_start=prev.q_start, q_end=grp.q_end, kv_slices=prev.kv_slices, is_causal=False
                    )
                else:
                    deduped.append(grp)

            kv_materialized = sum(grp.kv_len for grp in deduped)
            kv_ratio = kv_materialized / float(spec.total_kv)
            if kv_ratio <= max_kv_duplication:
                return PreparedAttentionPlan(
                    mode="varlen_merged",
                    backend=backend,
                    merged_groups=tuple(deduped),
                    kv_duplication_ratio=kv_ratio,
                )

        dense = spec.build_dense_mask(device=device).unsqueeze(0).unsqueeze(0).contiguous()
        return PreparedAttentionPlan(
            mode="dense_mask", backend=backend, dense_mask=dense.contiguous(), kv_duplication_ratio=1.0
        )

    if not torch.is_tensor(mask_or_spec):
        raise TypeError(f"Unsupported attention mask/spec type: {type(mask_or_spec).__name__}")

    if mask_or_spec.dtype != torch.bool:
        raise TypeError(f"PreparedAttentionPlan requires a boolean visibility mask, got {mask_or_spec.dtype}")
    mask = mask_or_spec.to(device=device)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    elif mask.ndim != 4:
        raise ValueError(f"Boolean attention mask must be 2D, 3D or 4D, got shape {tuple(mask.shape)}")
    return PreparedAttentionPlan(
        mode="dense_mask", backend=backend, dense_mask=mask.contiguous(), kv_duplication_ratio=1.0
    )


class AttentionPlanCache:
    """Bounded LRU cache holding step-compiled :class:`PreparedAttentionPlan` objects without leaking tensors.

    Keeps a reference to the source mask key inside the bounded cache (default ``max_entries=16``) so Python
    object ``id``s cannot be recycled while cached, and exposes :meth:`clear` for explicit step boundaries.
    """

    def __init__(
        self,
        max_entries: int = 16,
        *,
        max_kv_duplication: float = 1.5,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = int(max_entries)
        self.max_kv_duplication = float(max_kv_duplication)
        self._entries: "OrderedDict[Tuple, Tuple[object, PreparedAttentionPlan]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_or_compile(
        self,
        mask_or_spec: Union[None, torch.Tensor, SegmentMaskSpec, VisibilitySpec],
        *,
        device: torch.device,
        backend: str = "auto",
    ) -> PreparedAttentionPlan:
        if mask_or_spec is None:
            return PreparedAttentionPlan(
                mode="full_zero_copy",
                backend=backend,
                kv_duplication_ratio=0.0,
            )
        if torch.is_tensor(mask_or_spec):
            key: Tuple = (
                "tensor",
                id(mask_or_spec),
                mask_or_spec._version,
                tuple(mask_or_spec.shape),
                device,
                backend,
            )
        else:
            spec = (
                VisibilitySpec.from_segment_spec(mask_or_spec)
                if isinstance(mask_or_spec, SegmentMaskSpec)
                else mask_or_spec
            )
            key = ("spec", spec, device, backend)

        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return cached[1]

        self.misses += 1
        plan = compile_attention_plan(
            mask_or_spec,
            device=device,
            backend=backend,
            max_kv_duplication=self.max_kv_duplication,
        )
        self._entries[key] = (mask_or_spec, plan)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return plan

    def clear(self) -> None:
        self._entries.clear()


def execute_disjoint_substreams(
    q_cat: torch.Tensor,
    k_cat: torch.Tensor,
    v_cat: torch.Tensor,
    substream_lengths: Sequence[int],
    substream_masks: Optional[Sequence[Optional[torch.Tensor]]] = None,
    *,
    backend: str = "auto",
    plan_cache: Optional[AttentionPlanCache] = None,
    scale: Optional[float] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Execute block-diagonal substream self-attention (e.g. HBridge outer layers) on ``BNSD`` tensors.

    When all substreams use unmasked full self-attention, packs all substreams across the batch into a
    single zero-duplication ``ColoAttention.attention_varlen`` call; otherwise reuses cached per-substream
    plans from ``plan_cache``.
    """
    lengths = [int(x) for x in substream_lengths]
    if sum(lengths) != q_cat.shape[2] or k_cat.shape[2] != q_cat.shape[2]:
        raise ValueError(f"substream_lengths sum ({sum(lengths)}) must equal sequence length ({q_cat.shape[2]})")
    masks = [None] * len(lengths) if substream_masks is None else list(substream_masks)
    if len(masks) != len(lengths):
        raise ValueError("substream_lengths and substream_masks must have equal length")

    if all(m is None for m in masks):
        batch = q_cat.shape[0]
        q_parts = q_cat.split(lengths, dim=2)
        k_parts = k_cat.split(lengths, dim=2)
        v_parts = v_cat.split(lengths, dim=2)
        packed_q = torch.cat([part.transpose(1, 2).flatten(0, 1) for part in q_parts], dim=0)
        packed_k = torch.cat([part.transpose(1, 2).flatten(0, 1) for part in k_parts], dim=0)
        packed_v = torch.cat([part.transpose(1, 2).flatten(0, 1) for part in v_parts], dim=0)
        flat_lengths: List[int] = []
        for length in lengths:
            flat_lengths.extend([length] * batch)
        out_packed = PackedAttentionLayout.from_lengths(flat_lengths, flat_lengths).attention(
            packed_q, packed_k, packed_v, backend=backend, is_causal=False, scale=scale, dropout_p=dropout_p
        )
        chunks = out_packed.split([batch * length for length in lengths], dim=0)
        restored = [chunk.unflatten(0, (batch, length)).transpose(1, 2) for chunk, length in zip(chunks, lengths)]
        return torch.cat(restored, dim=2)

    outputs = []
    offset = 0
    for length, sub_mask in zip(lengths, masks):
        sl = slice(offset, offset + length)
        if plan_cache is not None:
            plan = plan_cache.get_or_compile(sub_mask, device=q_cat.device, backend=backend)
        else:
            plan = compile_attention_plan(sub_mask, device=q_cat.device, backend=backend)
        outputs.append(
            plan.execute(q_cat[:, :, sl, :], k_cat[:, :, sl, :], v_cat[:, :, sl, :], scale=scale, dropout_p=dropout_p)
        )
        offset += length
    return torch.cat(outputs, dim=2)
