import math
import sys
from unittest import mock

import pytest
import torch

from colossalai.accelerator import get_accelerator
from colossalai.kernel.extensions import ALL_EXTENSIONS, FlashAttentionNpuExtension
from colossalai.kernel.extensions.pybind.flash_attention.flash_attention_npu import (
    CAUSAL_MASK_SIZE,
    resolve_fusion_attention_args,
)
from colossalai.kernel.kernel_loader import (
    FlashAttentionBackendLoader,
    FlashAttentionLoader,
    FlashAttentionWithCustomMaskLoader,
    KernelLoader,
)
from colossalai.shardformer.layer import AttnMaskType, ColoAttention, TwoWayPackedMeta, two_way_flat_attention

BATCH = 2
HEADS = 4
KV_HEADS = 2
SEQUENCE = 8
HEAD_DIM = 16
TOKENS = BATCH * SEQUENCE
CU_SEQLENS = torch.tensor([0, 7, TOKENS], dtype=torch.int32)


def _dense_tensors(heads=HEADS, sequence=SEQUENCE):
    """A dense BNSD batch: [batch, heads, sequence, head_dim]."""
    return tuple(torch.randn(BATCH, heads, sequence, HEAD_DIM) for _ in range(3))


def _packed_tensors(heads=HEADS):
    """A packed TND batch: [total_tokens, heads, head_dim]."""
    return tuple(torch.randn(TOKENS, heads, HEAD_DIM) for _ in range(3))


def _gqa_dense_tensors():
    """A dense grouped-query batch: four query heads and two key/value heads."""
    q = torch.randn(BATCH, HEADS, SEQUENCE, HEAD_DIM)
    k = torch.randn(BATCH, KV_HEADS, SEQUENCE, HEAD_DIM)
    return q, k, torch.randn_like(k)


def _gqa_packed_tensors():
    q = torch.randn(TOKENS, HEADS, HEAD_DIM)
    k = torch.randn(TOKENS, KV_HEADS, HEAD_DIM)
    return q, k, torch.randn_like(k)


def _tensors_of(kind, heads=HEADS):
    return _dense_tensors(heads) if kind == "dense" else _packed_tensors(heads)


def _gqa_tensors_of(kind):
    return _gqa_dense_tensors() if kind == "dense" else _gqa_packed_tensors()


def _length_kwargs(kind):
    """Packed calls are delimited by cumulative lengths; dense calls take none."""
    return {} if kind == "dense" else {"cu_seqlens_q": CU_SEQLENS, "cu_seqlens_kv": CU_SEQLENS}


def _expected_layout(kind):
    return "BNSD" if kind == "dense" else "TND"


def _assert_compressed_causal_mask(mask):
    assert mask.dtype is torch.bool
    assert mask.shape == (CAUSAL_MASK_SIZE, CAUSAL_MASK_SIZE)
    assert not mask[0, 0]
    assert mask[0, 1]
    assert not mask[-1, 0]
    assert not mask[-1, -1]
    row = CAUSAL_MASK_SIZE // 2
    assert not mask[row, : row + 1].any()
    assert mask[row, row + 1 :].all()


class _RecordingFusionAttention:
    """A stand-in for ``torch_npu`` that records how the kernel would have been called."""

    def __init__(self):
        self.calls = []

    def npu_fusion_attention(self, *arguments, **keywords):
        self.calls.append((arguments, keywords))
        return (arguments[0],)


@pytest.mark.parametrize("kind", ["dense", "packed"])
def test_head_count_and_scale_follow_the_tensor_rank(kind):
    q, k, v = _tensors_of(kind)

    arguments = resolve_fusion_attention_args(q, k, v, **_length_kwargs(kind))

    assert arguments["head_num"] == HEADS
    assert arguments["input_layout"] == _expected_layout(kind)
    assert arguments["scale"] == pytest.approx(1 / math.sqrt(HEAD_DIM))
    assert arguments["keep_prob"] == 1.0


@pytest.mark.parametrize("kind", ["dense", "packed"])
def test_gqa_head_counts_are_read_from_the_tensor_shapes(kind):
    q, k, v = _gqa_tensors_of(kind)

    arguments = resolve_fusion_attention_args(q, k, v, **_length_kwargs(kind))

    # head_num stays the query count; the kernel infers the key/value count from k/v.
    assert arguments["head_num"] == HEADS
    assert arguments["input_layout"] == _expected_layout(kind)
    assert arguments["scale"] == pytest.approx(1 / math.sqrt(HEAD_DIM))


def test_gqa_accepts_a_single_key_value_head():
    q, _, _ = _packed_tensors()
    k = torch.randn(TOKENS, 1, HEAD_DIM)
    v = torch.randn_like(k)

    arguments = resolve_fusion_attention_args(q, k, v, **_length_kwargs("packed"))

    assert arguments["head_num"] == HEADS


def test_missing_mask_is_passed_as_none_instead_of_crashing():
    q, k, v = _dense_tensors()

    arguments = resolve_fusion_attention_args(q, k, v)

    assert arguments["atten_mask"] is None
    assert arguments["actual_seq_qlen"] is None
    assert arguments["actual_seq_kvlen"] is None


def test_packed_full_attention_never_receives_a_mask():
    q, k, v = _packed_tensors()

    arguments = resolve_fusion_attention_args(q, k, v, **_length_kwargs("packed"))

    assert arguments["atten_mask"] is None
    assert arguments["actual_seq_qlen"] == [7, TOKENS]
    assert arguments["actual_seq_kvlen"] == [7, TOKENS]
    assert arguments["sparse_mode"] == 0


def test_dropout_is_turned_into_keep_probability():
    q, k, v = _dense_tensors()

    assert resolve_fusion_attention_args(q, k, v, dropout_p=0.1)["keep_prob"] == pytest.approx(0.9)


def test_dense_causal_call_passes_the_compressed_mask():
    q, k, v = _dense_tensors()

    arguments = resolve_fusion_attention_args(q, k, v, is_causal=True)

    _assert_compressed_causal_mask(arguments["atten_mask"])
    assert arguments["sparse_mode"] == 3, "the compressed mask is read with the right-down causal window"


def test_packed_causal_call_passes_the_compressed_mask():
    q, k, v = _packed_tensors()

    arguments = resolve_fusion_attention_args(q, k, v, is_causal=True, **_length_kwargs("packed"))

    _assert_compressed_causal_mask(arguments["atten_mask"])
    assert arguments["sparse_mode"] == 3


def test_causal_mask_is_shared_by_dense_and_packed_calls():
    dense_q, dense_k, dense_v = _dense_tensors()
    packed_q, packed_k, packed_v = _packed_tensors()
    masks = [
        resolve_fusion_attention_args(dense_q, dense_k, dense_v, is_causal=True)["atten_mask"],
        resolve_fusion_attention_args(packed_q, packed_k, packed_v, is_causal=True, **_length_kwargs("packed"))[
            "atten_mask"
        ],
        resolve_fusion_attention_args(dense_q[:, :, :4], dense_k[:, :, :4], dense_v[:, :, :4], is_causal=True)[
            "atten_mask"
        ],
    ]

    assert all(mask is masks[0] for mask in masks), "one compressed mask must serve every shape and layout"
    assert all(mask.data_ptr() == masks[0].data_ptr() for mask in masks)


def test_floating_point_mask_is_read_as_non_zero_means_masked():
    q, k, v = _dense_tensors()
    additive_mask = torch.zeros(SEQUENCE, SEQUENCE)
    additive_mask[0, 1] = torch.finfo(additive_mask.dtype).min

    arguments = resolve_fusion_attention_args(q, k, v, attention_mask=additive_mask)

    assert arguments["atten_mask"].dtype is torch.bool
    assert arguments["atten_mask"][0, 0, 0, 1]
    assert not arguments["atten_mask"][0, 0, 0, 0]
    assert arguments["sparse_mode"] == 0


def test_boolean_mask_is_promoted_to_four_dimensions():
    q, k, v = _dense_tensors()
    two_dimensional = torch.zeros(SEQUENCE, SEQUENCE, dtype=torch.bool)
    three_dimensional = two_dimensional.unsqueeze(0).expand(BATCH, SEQUENCE, SEQUENCE)
    four_dimensional = two_dimensional.unsqueeze(0).unsqueeze(0)

    expected_shape = {
        2: (1, 1, SEQUENCE, SEQUENCE),
        3: (BATCH, 1, SEQUENCE, SEQUENCE),
        4: (1, 1, SEQUENCE, SEQUENCE),
    }
    for mask in (two_dimensional, three_dimensional, four_dimensional):
        atten_mask = resolve_fusion_attention_args(q, k, v, attention_mask=mask)["atten_mask"]
        assert atten_mask.shape == expected_shape[mask.dim()]


def test_uint8_mask_is_read_like_a_boolean_mask():
    q, k, v = _dense_tensors()
    mask = torch.zeros(SEQUENCE, SEQUENCE, dtype=torch.uint8)
    mask[0, 0] = 1

    atten_mask = resolve_fusion_attention_args(q, k, v, attention_mask=mask)["atten_mask"]

    assert atten_mask.dtype is torch.bool
    assert atten_mask[0, 0, 0, 0]


def test_mask_shape_must_match_the_sequences():
    q, k, v = _dense_tensors()

    with pytest.raises(ValueError, match="does not match q"):
        resolve_fusion_attention_args(q, k, v, attention_mask=torch.zeros(SEQUENCE, SEQUENCE + 1, dtype=torch.bool))


def test_mask_batch_and_head_dimensions_are_validated():
    q, k, v = _dense_tensors()

    with pytest.raises(ValueError, match="does not match q"):
        resolve_fusion_attention_args(
            q, k, v, attention_mask=torch.zeros(BATCH + 1, 1, SEQUENCE, SEQUENCE, dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="does not match q"):
        resolve_fusion_attention_args(
            q, k, v, attention_mask=torch.zeros(1, HEADS + 1, SEQUENCE, SEQUENCE, dtype=torch.bool)
        )


def test_integer_mask_is_rejected():
    q, k, v = _dense_tensors()

    with pytest.raises(TypeError, match="boolean, uint8 or floating point"):
        resolve_fusion_attention_args(q, k, v, attention_mask=torch.zeros(SEQUENCE, SEQUENCE, dtype=torch.int32))


def test_padded_sequences_are_described_by_cumulative_lengths():
    q, k, v = _packed_tensors()
    cu_seqlens = torch.tensor([0, 3, 8, TOKENS], dtype=torch.int32)

    arguments = resolve_fusion_attention_args(q, k, v, cu_seqlens_q=cu_seqlens)

    assert arguments["actual_seq_qlen"] == [3, 8, TOKENS]
    assert arguments["actual_seq_kvlen"] == [3, 8, TOKENS]
    assert arguments["input_layout"] == "TND"


def test_zero_length_query_sequence_is_allowed():
    q, k, v = _packed_tensors()
    cu_seqlens = torch.tensor([0, 3, 3, TOKENS], dtype=torch.int32)

    arguments = resolve_fusion_attention_args(
        q, k, v, is_causal=True, cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens
    )

    assert arguments["actual_seq_qlen"] == [3, 3, TOKENS]
    assert arguments["sparse_mode"] == 3


def test_query_without_keys_is_rejected():
    q, k, v = _packed_tensors()

    with pytest.raises(ValueError, match="no key/value tokens"):
        resolve_fusion_attention_args(
            q,
            k,
            v,
            cu_seqlens_q=torch.tensor([0, 3, 8, TOKENS], dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, 3, 3, TOKENS], dtype=torch.int32),
        )


def test_causal_packed_call_rejects_a_query_longer_than_its_keys():
    q, k, v = _packed_tensors()

    with pytest.raises(ValueError, match="no longer than its key/value sequence"):
        resolve_fusion_attention_args(
            q,
            k,
            v,
            is_causal=True,
            cu_seqlens_q=torch.tensor([0, 5, TOKENS], dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, 3, TOKENS], dtype=torch.int32),
        )


def test_packed_layout_rejects_a_dense_mask():
    q, k, v = _packed_tensors()

    with pytest.raises(NotImplementedError, match="does not accept a dense attention_mask"):
        resolve_fusion_attention_args(
            q,
            k,
            v,
            attention_mask=torch.zeros(SEQUENCE, SEQUENCE, dtype=torch.bool),
            **_length_kwargs("packed"),
        )


def test_packed_layout_reads_an_empty_sentinel_mask_as_none():
    q, k, v = _packed_tensors()

    full = resolve_fusion_attention_args(q, k, v, attention_mask=torch.empty(0), **_length_kwargs("packed"))
    causal = resolve_fusion_attention_args(
        q, k, v, attention_mask=torch.empty(0), is_causal=True, **_length_kwargs("packed")
    )

    assert full["atten_mask"] is None
    assert full["sparse_mode"] == 0
    _assert_compressed_causal_mask(causal["atten_mask"])


def test_dense_layout_rejects_cumulative_lengths():
    q, k, v = _dense_tensors()

    with pytest.raises(ValueError, match="cannot describe variable-length sequences"):
        resolve_fusion_attention_args(q, k, v, cu_seqlens_q=torch.tensor([0, 3, 8], dtype=torch.int32))


@pytest.mark.parametrize(
    "cu_seqlens, error, message",
    [
        (torch.tensor([3, 8, TOKENS], dtype=torch.int32), ValueError, "start at 0"),
        (torch.tensor([0, 8, 7, TOKENS], dtype=torch.int32), ValueError, "non-decreasing"),
        (torch.tensor([0, 5, 12], dtype=torch.int32), ValueError, "end at"),
        (torch.tensor([0.0, 8.0, float(TOKENS)]), TypeError, "integers"),
        (torch.tensor(TOKENS, dtype=torch.int32), ValueError, "1D prefix sum"),
    ],
)
def test_invalid_cumulative_lengths_are_rejected(cu_seqlens, error, message):
    q, k, v = _packed_tensors()

    with pytest.raises(error, match=message):
        resolve_fusion_attention_args(q, k, v, cu_seqlens_q=cu_seqlens)


def test_packed_lengths_must_agree_on_the_number_of_sequences():
    q, k, v = _packed_tensors()

    with pytest.raises(ValueError, match="same number of sequences"):
        resolve_fusion_attention_args(
            q,
            k,
            v,
            cu_seqlens_q=torch.tensor([0, 7, TOKENS], dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, 5, 9, TOKENS], dtype=torch.int32),
        )


def test_mixed_dense_and_packed_ranks_are_rejected():
    q, _, _ = _dense_tensors()
    k, v = _packed_tensors()[:2]

    with pytest.raises(ValueError, match="dense 4D"):
        resolve_fusion_attention_args(q, k, v)


@pytest.mark.parametrize("kind", ["dense", "packed"])
@pytest.mark.parametrize("kv_heads", [3, 5])
def test_non_divisible_head_counts_are_rejected(kind, kv_heads):
    q, _, _ = _tensors_of(kind)
    if kind == "packed":
        k = torch.randn(TOKENS, kv_heads, HEAD_DIM)
    else:
        k = torch.randn(BATCH, kv_heads, SEQUENCE, HEAD_DIM)
    v = torch.randn_like(k)

    with pytest.raises(ValueError, match="multiple of the number of key/value heads"):
        resolve_fusion_attention_args(q, k, v, **_length_kwargs(kind))


def test_max_sequence_length_is_checked_but_no_longer_sizes_the_mask():
    q, k, v = _packed_tensors()

    arguments = resolve_fusion_attention_args(
        q, k, v, is_causal=True, max_seqlen_q=9, max_seqlen_kv=9, **_length_kwargs("packed")
    )
    _assert_compressed_causal_mask(arguments["atten_mask"])

    with pytest.raises(ValueError, match="smaller than the longest sequence"):
        resolve_fusion_attention_args(q, k, v, is_causal=True, max_seqlen_q=4, **_length_kwargs("packed"))


def test_availability_follows_the_accelerator():
    is_available = FlashAttentionNpuExtension().is_available()

    if get_accelerator().name != "npu":
        assert is_available is False, "the NPU kernel must not be selected on a non-NPU machine"


def test_npu_extension_is_reachable_through_the_attention_loaders():
    assert FlashAttentionNpuExtension in ALL_EXTENSIONS
    assert FlashAttentionNpuExtension in FlashAttentionLoader.REGISTRY
    assert FlashAttentionNpuExtension in FlashAttentionWithCustomMaskLoader.REGISTRY


def test_loaded_kernel_advertises_the_window_it_builds(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", _RecordingFusionAttention())

    assert FlashAttentionNpuExtension().load().supports_internal_causal_window is True


def test_explicit_npu_dense_preserves_mask_polarity_and_empty_row_gradients(monkeypatch):
    recorder = _RecordingFusionAttention()
    monkeypatch.setitem(sys.modules, "torch_npu", recorder)
    monkeypatch.setattr(ColoAttention, "_select_backend", lambda *args: "npu")
    kernel = FlashAttentionNpuExtension().load(strict=True)
    monkeypatch.setattr(FlashAttentionBackendLoader, "load", lambda backend: kernel)
    q = torch.randn(1, 2, 3, 16, requires_grad=True)
    k = v = torch.randn(1, 2, 2, 16)
    mask = torch.tensor([[True, True], [True, True], [False, True]])

    output = ColoAttention.attention(
        q, k, v, attention_mask=mask, backend="npu", is_causal=True, causal_alignment="lower_right"
    )

    _, kwargs = recorder.calls[0]
    # The first row has no legal key. The kernel receives a safe row and the public output is zero.
    assert torch.equal(kwargs["atten_mask"][0, 0], torch.tensor([[False, True], [False, True], [True, False]]))
    assert torch.count_nonzero(output[:, :, 0]) == 0
    output.sum().backward()
    assert torch.count_nonzero(q.grad[:, :, 0]) == 0
    assert torch.all(q.grad[:, :, 1:] == 1)


def test_padded_batch_is_unpadded_before_the_kernel(monkeypatch):
    recorder = _RecordingFusionAttention()
    monkeypatch.setitem(sys.modules, "torch_npu", recorder)
    flash_attention = FlashAttentionNpuExtension().load()
    q, k, v = _dense_tensors()
    q_indices = torch.tensor([0, 1, 2, 8, 9, 10, 11, 12])
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)

    output = flash_attention(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        q_indices=q_indices,
        kv_indices=q_indices,
    )

    arguments, keywords = recorder.calls[0]
    packed_q, packed_k, packed_v, head_num, input_layout = arguments
    assert packed_q.shape == (q_indices.numel(), HEADS, HEAD_DIM)
    assert packed_k.shape == packed_q.shape and packed_v.shape == packed_q.shape
    assert head_num == HEADS
    assert input_layout == "TND"
    assert keywords["actual_seq_qlen"] == [3, 8]
    assert keywords["actual_seq_kvlen"] == [3, 8]
    assert "atten_mask" not in keywords, "the padding is gone, so the packed path needs no dense mask"
    assert output.shape == q.shape
    # The kernel output is written back to the un-padded positions and the padding positions stay zero.
    restored = output.transpose(1, 2).reshape(-1, HEADS, HEAD_DIM)
    assert torch.equal(restored[q_indices], packed_q)
    assert torch.count_nonzero(restored) == packed_q.numel()


def test_padded_gqa_batch_unpads_kv_with_its_own_head_count(monkeypatch):
    recorder = _RecordingFusionAttention()
    monkeypatch.setitem(sys.modules, "torch_npu", recorder)
    flash_attention = FlashAttentionNpuExtension().load()
    q, k, v = _gqa_dense_tensors()
    q_indices = torch.tensor([0, 1, 2, 8, 9, 10, 11, 12])
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)

    output = flash_attention(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        q_indices=q_indices,
        kv_indices=q_indices,
    )

    arguments, keywords = recorder.calls[0]
    packed_q, packed_k, packed_v, head_num, input_layout = arguments
    assert packed_q.shape == (q_indices.numel(), HEADS, HEAD_DIM)
    assert packed_k.shape == (q_indices.numel(), KV_HEADS, HEAD_DIM)
    assert packed_v.shape == packed_k.shape
    assert head_num == HEADS
    assert input_layout == "TND"
    assert keywords["actual_seq_qlen"] == [3, 8]
    assert keywords["actual_seq_kvlen"] == [3, 8]
    assert output.shape == q.shape


def test_padded_causal_batch_receives_the_compressed_mask(monkeypatch):
    recorder = _RecordingFusionAttention()
    monkeypatch.setitem(sys.modules, "torch_npu", recorder)
    flash_attention = FlashAttentionNpuExtension().load()
    q, k, v = _dense_tensors()
    q_indices = torch.tensor([0, 1, 2, 8, 9, 10, 11, 12])
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)

    flash_attention(
        q,
        k,
        v,
        is_causal=True,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        q_indices=q_indices,
        kv_indices=q_indices,
        max_seqlen_q=5,
    )

    _, keywords = recorder.calls[0]
    assert keywords["sparse_mode"] == 3
    _assert_compressed_causal_mask(keywords["atten_mask"])


def test_two_way_packed_gqa_reaches_the_kernel(monkeypatch):
    recorder = _RecordingFusionAttention()
    monkeypatch.setitem(sys.modules, "torch_npu", recorder)
    kernel = FlashAttentionNpuExtension().load_varlen()
    monkeypatch.setattr(ColoAttention, "_select_backend", lambda *args: "npu")
    monkeypatch.setattr(FlashAttentionBackendLoader, "load", lambda backend, packed: kernel)

    meta = TwoWayPackedMeta([3, 2], [4, 5])
    generator = torch.Generator().manual_seed(7)
    q_ar = torch.randn(meta.total_ar_tokens, HEADS, HEAD_DIM, generator=generator)
    q_dm = torch.randn(meta.total_dm_tokens, HEADS, HEAD_DIM, generator=generator)
    k_ar = torch.randn(meta.total_ar_tokens, KV_HEADS, HEAD_DIM, generator=generator)
    k_dm = torch.randn(meta.total_dm_tokens, KV_HEADS, HEAD_DIM, generator=generator)
    v_ar = torch.randn(meta.total_ar_tokens, KV_HEADS, HEAD_DIM, generator=generator)
    v_dm = torch.randn(meta.total_dm_tokens, KV_HEADS, HEAD_DIM, generator=generator)

    two_way_flat_attention(q_ar, k_ar, v_ar, q_dm, k_dm, v_dm, meta, backend="npu")

    assert len(recorder.calls) == 2
    for arguments, keywords in recorder.calls:
        packed_q, packed_k, packed_v, head_num, input_layout = arguments
        assert packed_q.size(1) == HEADS
        assert packed_k.size(1) == KV_HEADS
        assert packed_v.size(1) == KV_HEADS
        assert head_num == HEADS
        assert input_layout == "TND"
    # The first call is the causal AR block, the second the full DM block.
    assert recorder.calls[0][1]["sparse_mode"] == 3
    assert "atten_mask" not in recorder.calls[1][1]


def test_entry_forwards_only_the_kernel_arguments():
    forwarded = []

    def fake_attention(*args, **kwargs):
        forwarded.append(kwargs)
        return args[0]

    q, k, v = _dense_tensors()
    with mock.patch.object(ColoAttention, "_dispatch_kernel", return_value=fake_attention):
        ColoAttention.attention(q, k, v)

    assert "qkv_layout" not in forwarded[-1], "the public entry must not forward a layout keyword"
    assert forwarded[-1]["attention_mask"] is None
    assert forwarded[-1]["is_causal"] is False


@pytest.mark.parametrize("backend", [None, "auto", "npu", "sdpa"])
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "TND"])
def test_entry_rejects_removed_layout_keyword(backend, layout):
    q, k, v = _dense_tensors()

    with mock.patch.object(ColoAttention, "_dispatch_kernel") as legacy_dispatch:
        with mock.patch.object(ColoAttention, "_attention_explicit") as explicit_dispatch:
            with pytest.raises(TypeError, match="qkv_layout has been removed"):
                ColoAttention.attention(q, k, v, backend=backend, qkv_layout=layout)
    legacy_dispatch.assert_not_called()
    explicit_dispatch.assert_not_called()


def test_entry_rejects_packed_tensors():
    q, k, v = _packed_tensors()

    with pytest.raises(ValueError, match="attention_varlen"):
        ColoAttention.attention(q, k, v)


def test_entry_can_request_causal_attention_without_a_dense_mask():
    q, k, v = _dense_tensors()
    forwarded = []

    def fake_attention(*args, **kwargs):
        forwarded.append(kwargs)
        return args[0]

    with mock.patch.object(ColoAttention, "_dispatch_kernel", return_value=fake_attention) as dispatch:
        ColoAttention.attention(q, k, v, attention_mask_type=AttnMaskType.CAUSAL)

    assert dispatch.call_args.args[1] is AttnMaskType.CAUSAL
    assert forwarded[-1]["attention_mask"] is None
    assert forwarded[-1]["is_causal"] is True


def test_entry_rejects_padding_attention_without_a_mask():
    q, k, v = _dense_tensors()

    with pytest.raises(ValueError, match="AttnMaskType.CUSTOM or AttnMaskType.CAUSAL"):
        ColoAttention.attention(q, k, v, attention_mask_type=AttnMaskType.PADDED)


def test_oversized_mask_needs_a_backend_that_builds_the_window_itself():
    q, k, v = _dense_tensors()
    attention_mask = torch.zeros(1, 1, SEQUENCE, SEQUENCE)

    def backend_without_window_support(*args, **kwargs):
        return args[0]

    with mock.patch.object(ColoAttention, "_dispatch_kernel", return_value=backend_without_window_support):
        with mock.patch("colossalai.shardformer.layer.attn.MEMORY_BOUND", 1):
            with pytest.raises(NotImplementedError, match="MEMORY_BOUND"):
                ColoAttention.attention(q, k, v, attention_mask=attention_mask, attention_mask_type=AttnMaskType.CAUSAL)

            backend_without_window_support.supports_internal_causal_window = True
            assert (
                ColoAttention.attention(q, k, v, attention_mask=attention_mask, attention_mask_type=AttnMaskType.CAUSAL)
                is q
            )


def _stub_kernel(supports_window=False):
    def attention(*args, **kwargs):
        return args[0]

    if supports_window:
        attention.supports_internal_causal_window = True
    return attention


class _ExplodingLoader(KernelLoader):
    """A loader that fails the test if the dispatch loads it."""

    REGISTRY = []

    def load(self, ext_name=None):
        raise AssertionError("the dispatch loaded a kernel it cannot use")


def _pin_kernel_dispatch(monkeypatch, dispatch_map):
    monkeypatch.setattr(ColoAttention, "_kernel_dispatch_map", {torch.bfloat16: dispatch_map})
    monkeypatch.setattr(ColoAttention, "_flash_kernel_dispatch", _ExplodingLoader())
    monkeypatch.setattr("colossalai.shardformer.layer.attn.MEMORY_BOUND", 1)


def test_oversized_causal_call_keeps_a_kernel_that_builds_the_window(monkeypatch):
    window_kernel = _stub_kernel(supports_window=True)
    _pin_kernel_dispatch(monkeypatch, {AttnMaskType.CAUSAL: window_kernel})

    assert ColoAttention._dispatch_kernel(torch.bfloat16, AttnMaskType.CAUSAL, 1) is window_kernel


@pytest.mark.parametrize("mask_type", [None, AttnMaskType.CUSTOM])
def test_oversized_full_call_never_loads_the_causal_kernel(monkeypatch, mask_type):
    full_kernel = _stub_kernel()
    _pin_kernel_dispatch(monkeypatch, {mask_type: full_kernel})

    assert ColoAttention._dispatch_kernel(torch.bfloat16, mask_type, 1) is full_kernel


def test_oversized_causal_call_falls_back_to_the_causal_kernel(monkeypatch):
    plain_kernel = _stub_kernel()
    causal_kernel = _stub_kernel(supports_window=True)
    loaded = []

    class _RecordingLoader(KernelLoader):
        REGISTRY = []

        def load(self, ext_name=None):
            loaded.append(True)
            return causal_kernel

    monkeypatch.setattr(ColoAttention, "_kernel_dispatch_map", {torch.bfloat16: {AttnMaskType.CAUSAL: plain_kernel}})
    monkeypatch.setattr(ColoAttention, "_flash_kernel_dispatch", _RecordingLoader())
    monkeypatch.setattr("colossalai.shardformer.layer.attn.MEMORY_BOUND", 1)

    assert ColoAttention._dispatch_kernel(torch.bfloat16, AttnMaskType.CAUSAL, 1) is causal_kernel
    assert loaded == [True]
