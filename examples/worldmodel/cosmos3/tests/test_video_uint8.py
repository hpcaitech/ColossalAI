"""The device uint8 path must reproduce the host pad/normalise path it replaces."""

import pytest
import torch

from examples.worldmodel.cosmos3.droid_dataset import resize_and_reflect_pad
from examples.worldmodel.cosmos3.video_uint8 import pad_normalize_torch, reflect_pad_last2


def host_reference(video, target_h, target_w, pad_columns=None):
    padded, content_hw = resize_and_reflect_pad(video.float(), target_h, target_w, pad_columns=pad_columns)
    return padded / 127.5 - 1.0, content_hw


def test_the_device_path_matches_the_host_path():
    video = torch.randint(0, 256, (3, 2, 5, 7), dtype=torch.uint8)
    pad_h, pad_w = 3, 4

    expected, _ = host_reference(video, 5 + pad_h, 7 + pad_w)
    actual = pad_normalize_torch(video, pad_h, pad_w, torch.float32)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_bf16_cast_before_padding_is_exact():
    video = torch.randint(0, 256, (3, 2, 5, 7), dtype=torch.uint8)
    pad_h, pad_w = 3, 4

    expected, _ = host_reference(video, 5 + pad_h, 7 + pad_w)
    actual = pad_normalize_torch(video, pad_h, pad_w, torch.bfloat16)

    # Reflection copies values, so casting before or after the pad is the same operation.
    torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), rtol=0, atol=0)


def test_a_pad_as_wide_as_the_side_replicates_the_edge_like_the_host_path():
    """Reflection cannot produce ``side`` padded entries, only ``side - 1``.

    Treating an unset --vae-content-pad as the recipe's full canvas is what first makes ``pad_w == W``
    reachable: a 360x320 composite on a 640x640 canvas asks for 320 columns from a 320-wide image. The
    device path used to return 640x639 -- an odd width the Wan VAE's patch_size=2 rejects -- because the
    mirror slice tops out at 319 columns. The host path already falls back to edge replication here, and
    it chooses one mode for both dimensions, so the device path has to make the same joint choice.
    """
    video = torch.randint(0, 256, (3, 2, 360, 320), dtype=torch.uint8)
    pad_h, pad_w = 280, 320  # 640x640 canvas: pad_w == W, pad_h < H

    expected, _ = host_reference(video, 640, 640)
    actual = pad_normalize_torch(video, pad_h, pad_w, torch.float32)

    assert tuple(actual.shape[-2:]) == (640, 640)
    assert actual.shape[-1] % 2 == 0  # the VAE's patch_size=2 needs an even width
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_mode_choice_is_joint_across_both_dimensions():
    """One dimension needing replication puts both on it, which is what the host path does."""
    video = torch.randint(0, 256, (3, 1, 100, 100), dtype=torch.uint8)
    for pad_h, pad_w in (
        (0, 100),
        (100, 0),
        (99, 100),
        (100, 99),
        (99, 99),
        (0, 150),
        (150, 0),
        (150, 150),
        (99, 250),
        (250, 99),
    ):
        expected, _ = host_reference(video, 100 + pad_h, 100 + pad_w)
        actual = pad_normalize_torch(video, pad_h, pad_w, torch.float32)
        assert tuple(actual.shape[-2:]) == (100 + pad_h, 100 + pad_w), (pad_h, pad_w)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"pad_h={pad_h} pad_w={pad_w}")


def test_a_content_pad_keeps_the_full_canvas_geometry():
    video = torch.randint(0, 256, (3, 2, 5, 7), dtype=torch.uint8)

    full, content_hw = host_reference(video, 8, 12)
    narrow, narrow_content_hw = host_reference(video, 8, 12, pad_columns=2)

    assert narrow_content_hw == content_hw
    assert narrow.shape[-1] < full.shape[-1]
    torch.testing.assert_close(narrow, full[..., : narrow.shape[-1]], rtol=0, atol=0)


@pytest.mark.parametrize("pad_h,pad_w", [(6, 1), (1, 8), (6, 8)])
def test_padding_larger_than_a_side_matches_host(pad_h, pad_w):
    video = torch.arange(5 * 7, dtype=torch.uint8).reshape(1, 1, 5, 7)
    expected, _ = host_reference(video, 5 + pad_h, 7 + pad_w)
    actual = pad_normalize_torch(video, pad_h, pad_w, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pad_h,pad_w", [(-1, 0), (0, -1), (-1, 2), (2, -1)])
def test_negative_padding_is_rejected(pad_h, pad_w):
    with pytest.raises(ValueError, match="non-negative"):
        reflect_pad_last2(torch.zeros(2, 3), pad_h, pad_w)


@pytest.mark.parametrize("shape,pad_h,pad_w", [((0, 3), 1, 0), ((2, 0), 0, 1), ((0, 0), 1, 1)])
def test_padding_empty_spatial_dimension_is_rejected(shape, pad_h, pad_w):
    with pytest.raises(ValueError, match="empty spatial dimension"):
        reflect_pad_last2(torch.empty(shape), pad_h, pad_w)


def test_empty_spatial_dimensions_with_no_padding_are_allowed():
    x = torch.empty(0, 0)
    assert reflect_pad_last2(x, 0, 0) is x


@pytest.mark.parametrize(
    "height,width,pad_h,pad_w,mode",
    [
        (1, 1, 1, 1, "replicate"),
        (1, 3, 0, 1, "reflect"),
        (3, 1, 1, 0, "reflect"),
        (361, 321, 279, 319, "reflect"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_degenerate_and_near_canvas_padding_matches_independent_reference(height, width, pad_h, pad_w, mode, dtype):
    # Explicit indices give an oracle independent of either padding implementation.
    video = ((torch.arange(height * width, dtype=torch.int64) * 37 + 11) % 256).to(torch.uint8)
    video = video.reshape(1, 1, height, width)
    rows = torch.arange(height + pad_h)
    cols = torch.arange(width + pad_w)
    if mode == "replicate":
        rows = rows.clamp(max=height - 1)
        cols = cols.clamp(max=width - 1)
    else:
        rows = torch.where(rows < height, rows, 2 * height - 2 - rows)
        cols = torch.where(cols < width, cols, 2 * width - 2 - cols)
    expected = (video.float() / 127.5 - 1.0).index_select(-2, rows).index_select(-1, cols).to(dtype)
    host, content_hw = host_reference(video, height + pad_h, width + pad_w)
    actual = pad_normalize_torch(video, pad_h, pad_w, dtype)

    assert content_hw == (height, width)
    assert tuple(actual.shape) == (1, 1, height + pad_h, width + pad_w)
    if (height + pad_h) % 2 == 0:
        assert actual.shape[-2] % 2 == 0
    if (width + pad_w) % 2 == 0:
        assert actual.shape[-1] % 2 == 0
    assert torch.equal(host.to(dtype), expected)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_non_uint8_video_is_rejected(dtype):
    video = torch.zeros((1, 1, 2, 2), dtype=dtype)
    with pytest.raises(TypeError, match="expected uint8 video"):
        pad_normalize_torch(video, 1, 1)
