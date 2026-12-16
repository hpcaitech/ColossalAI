"""Multi-stream Ulysses context parallelism and drop-in head-parallel attention wrappers.

Supports two complementary execution modes without modifying ``ShardConfig`` or ``HybridParallelPlugin``:
1. :class:`MultiStreamUlyssesContextParallel` (Sequence-Sharded Mode): Pads each heterogeneous modality
   stream independently to a multiple of ``cp_size``, shards along the sequence axis so norms, adaLN,
   projections, RoPE and FFNs run on ``1 / cp_size`` tokens, exchanges sequence for heads via
   :func:`~colossalai.shardformer.layer.ulysses.sequence_to_head`, trims padding back to the exact real
   stream lengths before attention (making arbitrary HBridge/history/dynamic masks completely transparent),
   then re-pads and restores sequence shards via :func:`~colossalai.shardformer.layer.ulysses.head_to_sequence`.
2. :func:`head_parallel_attention` (Drop-In Head-Sharded Mode): Shards only the ``H`` attention heads across
   ``process_group`` when a third-party model keeps outer token sequences replicated across ``process_group``
   (e.g. complex stateful history loops), dividing ``O(B * H * S^2)`` attention memory and compute by ``cp_size``
   while preserving exact ``1x`` gradients on every rank.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from colossalai.shardformer.layer._operation import gather_forward_reducescatter_backward
from colossalai.shardformer.layer.ulysses import head_to_sequence, sequence_to_head

__all__ = [
    "MultiStreamShardMeta",
    "MultiStreamUlyssesContextParallel",
    "head_parallel_attention",
]


class _SliceHeadsAllGatherBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, process_group, cp_rank: int, cp_size: int) -> torch.Tensor:
        ctx.process_group = process_group
        ctx.cp_size = cp_size
        heads = tensor.size(1)
        if heads % cp_size != 0:
            raise ValueError(f"Head count ({heads}) must be divisible by cp_size ({cp_size})")
        local_heads = heads // cp_size
        return tensor[:, cp_rank * local_heads : (cp_rank + 1) * local_heads].contiguous()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_contig = grad_output.contiguous()
        gathered = [torch.empty_like(grad_contig) for _ in range(ctx.cp_size)]
        dist.all_gather(gathered, grad_contig, group=ctx.process_group)
        return torch.cat(gathered, dim=1), None, None, None


class _AllGatherHeadsSliceBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_tensor: torch.Tensor, process_group, cp_rank: int, cp_size: int) -> torch.Tensor:
        ctx.cp_rank = cp_rank
        ctx.local_heads = local_tensor.size(1)
        contig = local_tensor.contiguous()
        gathered = [torch.empty_like(contig) for _ in range(cp_size)]
        dist.all_gather(gathered, contig, group=process_group)
        return torch.cat(gathered, dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        start = ctx.cp_rank * ctx.local_heads
        return grad_output[:, start : start + ctx.local_heads].contiguous(), None, None, None


class _GlooGatherReduceScatterBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_: torch.Tensor, process_group, dim: int) -> torch.Tensor:
        ctx.process_group = process_group
        ctx.dim = dim
        world_size = dist.get_world_size(process_group)
        contig = input_.contiguous()
        gathered = [torch.empty_like(contig) for _ in range(world_size)]
        dist.all_gather(gathered, contig, group=process_group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        world_size = dist.get_world_size(ctx.process_group)
        if grad_output.size(ctx.dim) % world_size != 0:
            raise ValueError(
                f"Dimension {ctx.dim} ({grad_output.size(ctx.dim)}) must be divisible by cp_size ({world_size})"
            )
        grad_chunks = [chunk.contiguous() for chunk in torch.chunk(grad_output, world_size, dim=ctx.dim)]
        output = torch.empty_like(grad_chunks[0])
        # PyTorch 2.5 Gloo supports reduce_scatter_tensor rather than list-based
        # reduce_scatter; concatenate along dim 0 to match its shape contract.
        dist.reduce_scatter_tensor(output, torch.cat(grad_chunks, dim=0), group=ctx.process_group)
        return output, None, None


def head_parallel_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attend_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    *,
    attention_mask: Optional[torch.Tensor] = None,
    process_group=None,
) -> torch.Tensor:
    """Shard ``BNSD`` attention across heads on ``process_group`` while outer sequences remain replicated."""
    cp_size = 1 if process_group is None else dist.get_world_size(process_group)
    if cp_size == 1:
        return attend_fn(q, k, v, attention_mask)
    cp_rank = dist.get_rank(process_group)
    q_local = _SliceHeadsAllGatherBackward.apply(q, process_group, cp_rank, cp_size)
    k_local = _SliceHeadsAllGatherBackward.apply(k, process_group, cp_rank, cp_size)
    v_local = _SliceHeadsAllGatherBackward.apply(v, process_group, cp_rank, cp_size)
    local_mask = attention_mask
    if attention_mask is not None and attention_mask.ndim == 4 and attention_mask.size(1) > 1:
        if attention_mask.size(1) != q.size(1):
            raise ValueError(
                f"Head-specific attention_mask dim 1 ({attention_mask.size(1)}) must match Q heads ({q.size(1)})"
            )
        local_heads = q.size(1) // cp_size
        local_mask = attention_mask[:, cp_rank * local_heads : (cp_rank + 1) * local_heads]
    out_local = attend_fn(q_local, k_local, v_local, local_mask)
    return _AllGatherHeadsSliceBackward.apply(out_local, process_group, cp_rank, cp_size)


class MultiStreamShardMeta:
    """Recorded real and padded per-rank lengths for a set of sequence-sharded modality streams."""

    def __init__(
        self, stream_names: Sequence[str], real_lengths: Sequence[int], local_lengths: Sequence[int], cp_size: int
    ):
        self.stream_names = tuple(stream_names)
        self.real_lengths = tuple(int(x) for x in real_lengths)
        self.local_lengths = tuple(int(x) for x in local_lengths)
        self.cp_size = int(cp_size)

    @property
    def total_real_length(self) -> int:
        return sum(self.real_lengths)


class MultiStreamUlyssesContextParallel:
    """Sequence-shard arbitrary heterogeneous token streams with exact Ulysses trim/re-pad attention exchanges.

    Follows the same gradient scaling contract as :class:`Cosmos3ContextParallel`: inputs are padded and chunked
    along ``seq_dim=1``, outputs are reassembled via ``gather_forward_reducescatter_backward`` and trimmed to
    ``real_len``, so standard mean gradient reduction across ``DP * CP`` produces the exact single-rank gradient
    on every parameter (embeddings, projections, norms, FFNs and output heads).
    """

    def __init__(self, process_group=None) -> None:
        if process_group is None and dist.is_initialized() and dist.get_world_size() > 1:
            raise ValueError("Pass an explicit process_group when world_size > 1")
        self.process_group = process_group
        self.cp_size = 1 if process_group is None else dist.get_world_size(process_group)
        self.cp_rank = 0 if process_group is None else dist.get_rank(process_group)

    @staticmethod
    def _pad_seq_dim1(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
        pad_tokens = target_len - tensor.size(1)
        if pad_tokens == 0:
            return tensor
        pad_spec = [0, 0] * (tensor.ndim - 2) + [0, pad_tokens]
        return F.pad(tensor, pad_spec)

    @staticmethod
    def _pad_seq_dim0(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
        pad_tokens = target_len - tensor.size(0)
        if pad_tokens == 0:
            return tensor
        pad_spec = [0, 0] * (tensor.ndim - 1) + [0, pad_tokens]
        return F.pad(tensor, pad_spec)

    def shard_tensor(self, tensor: torch.Tensor, *, seq_dim: int = 1) -> Tuple[torch.Tensor, int, int]:
        """Pad ``tensor`` along ``seq_dim`` (0 or 1) to a multiple of ``cp_size`` and return ``(shard, real_len, local_len)``."""
        if seq_dim not in (0, 1):
            raise ValueError(f"seq_dim must be 0 or 1, got {seq_dim}")
        real_len = int(tensor.size(seq_dim))
        if self.cp_size == 1:
            return tensor, real_len, real_len
        local_len = (real_len + self.cp_size - 1) // self.cp_size
        padded_len = local_len * self.cp_size
        padded = self._pad_seq_dim1(tensor, padded_len) if seq_dim == 1 else self._pad_seq_dim0(tensor, padded_len)
        shard = torch.chunk(padded, self.cp_size, dim=seq_dim)[self.cp_rank].contiguous()
        return shard, real_len, local_len

    def shard_streams(
        self,
        streams: Mapping[str, torch.Tensor],
        *,
        stream_order: Optional[Sequence[str]] = None,
        verify_across_ranks: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], MultiStreamShardMeta]:
        """Shard a dictionary of ``[B, S_m, ...]`` token streams in deterministic ``stream_order``."""
        names = list(stream_order) if stream_order is not None else list(streams.keys())
        real_lengths = [int(streams[name].size(1)) for name in names]
        if self.cp_size > 1 and verify_across_ranks:
            first_dev = streams[names[0]].device
            lengths_t = torch.tensor(real_lengths, dtype=torch.int64, device=first_dev)
            gathered = [torch.empty_like(lengths_t) for _ in range(self.cp_size)]
            dist.all_gather(gathered, lengths_t, group=self.process_group)
            expected = tuple(real_lengths)
            if any(tuple(x.tolist()) != expected for x in gathered):
                raise ValueError(
                    f"CP stream lengths must match across all ranks in process_group, got {[tuple(x.tolist()) for x in gathered]}"
                )

        sharded: Dict[str, torch.Tensor] = {}
        local_lengths: List[int] = []
        for name in names:
            shard, _, local_len = self.shard_tensor(streams[name], seq_dim=1)
            sharded[name] = shard
            local_lengths.append(local_len)
        return sharded, MultiStreamShardMeta(names, real_lengths, local_lengths, self.cp_size)

    def gather_streams(
        self,
        sharded_outputs: Mapping[str, torch.Tensor],
        meta: MultiStreamShardMeta,
    ) -> Dict[str, torch.Tensor]:
        """Reassemble full-sequence stream outputs ``[B, S_real_m, ...]`` with exact backward scaling."""
        if self.cp_size == 1:
            return {name: sharded_outputs[name] for name in meta.stream_names}
        use_gloo = dist.get_backend(self.process_group) == "gloo"
        restored: Dict[str, torch.Tensor] = {}
        for name, real_len in zip(meta.stream_names, meta.real_lengths):
            shard = sharded_outputs[name].contiguous()
            if use_gloo:
                full_padded = _GlooGatherReduceScatterBackward.apply(shard, self.process_group, 1)
            else:
                full_padded = gather_forward_reducescatter_backward(shard, self.process_group, dim=1)
            restored[name] = full_padded[:, :real_len]
        return restored

    def exchange_qkv_to_head(
        self,
        q_streams: Sequence[torch.Tensor],
        k_streams: Sequence[torch.Tensor],
        v_streams: Sequence[torch.Tensor],
        meta: MultiStreamShardMeta,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Exchange per-stream ``[B, L_m_local, H, D]`` tensors into trimmed ``BNSD`` ``[B, H_local, S_m_real, D]``."""
        if not (len(q_streams) == len(k_streams) == len(v_streams) == len(meta.real_lengths)):
            raise ValueError("Q/K/V stream lists must match MultiStreamShardMeta stream count")
        q_out, k_out, v_out = [], [], []
        for q_m, k_m, v_m, real_len in zip(q_streams, k_streams, v_streams, meta.real_lengths):
            if self.cp_size > 1:
                q_full = sequence_to_head(q_m, self.process_group, self.cp_size)[:, :real_len]
                k_full = sequence_to_head(k_m, self.process_group, self.cp_size)[:, :real_len]
                v_full = sequence_to_head(v_m, self.process_group, self.cp_size)[:, :real_len]
            else:
                q_full, k_full, v_full = q_m[:, :real_len], k_m[:, :real_len], v_m[:, :real_len]
            q_out.append(q_full.transpose(1, 2).contiguous())
            k_out.append(k_full.transpose(1, 2).contiguous())
            v_out.append(v_full.transpose(1, 2).contiguous())
        return q_out, k_out, v_out

    def exchange_output_to_sequence(
        self,
        attn_outputs_bnsd: Sequence[torch.Tensor],
        meta: MultiStreamShardMeta,
    ) -> List[torch.Tensor]:
        """Re-pad per-stream ``BNSD`` outputs ``[B, H_local, S_m_real, D]`` and scatter back to ``[B, L_m_local, H, D]``."""
        if len(attn_outputs_bnsd) != len(meta.real_lengths):
            raise ValueError("Attention output list length must match MultiStreamShardMeta stream count")
        seq_shards: List[torch.Tensor] = []
        for out_bnsd, real_len, local_len in zip(attn_outputs_bnsd, meta.real_lengths, meta.local_lengths):
            bshd = out_bnsd.transpose(1, 2)
            if bshd.size(1) != real_len:
                raise ValueError(f"Expected stream real length {real_len}, got {bshd.size(1)}")
            if self.cp_size == 1:
                seq_shards.append(bshd.contiguous())
                continue
            padded = self._pad_seq_dim1(bshd, local_len * self.cp_size)
            seq_shards.append(head_to_sequence(padded, self.process_group, self.cp_size))
        return seq_shards
