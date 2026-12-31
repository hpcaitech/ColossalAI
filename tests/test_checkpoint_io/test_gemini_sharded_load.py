"""Check Gemini checkpoint loading with real chunks on two CPU ranks."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from colossalai.accelerator import set_accelerator
from colossalai.booster.plugin.gemini_plugin import GeminiCheckpointIO
from colossalai.checkpoint_io import CheckpointIndexFile
from colossalai.zero import GeminiDDP


def _check_sharded_load(rank, directory):
    """Read the same files in opposite orders, as can happen with shard prefetch."""
    set_accelerator("cpu")
    dist.init_process_group(
        "gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        # Two parameters share the first chunk. The second straddles the rank boundary.
        values = torch.arange(24) + 0.1234
        state = dict(zip("abcd", values.split((2, 6, 8, 8))))
        module = nn.Module()
        index = CheckpointIndexFile()
        root = directory / str(rank)
        root.mkdir()
        for i, (name, tensor) in enumerate(state.items()):
            module.register_parameter(name, nn.Parameter(torch.zeros_like(tensor)))
            filename = f"{i if rank == 0 else len(state) - 1 - i}.bin"
            torch.save({name: tensor.clone()}, root / filename)
            index.append_weight_map(name, filename)
        index_path = root / "pytorch_model.bin.index.json"
        index.export(index_path)

        model = GeminiDDP(module, {2: {"chunk_size": 8, "keep_gathered": False}}, enable_async_reduce=False)
        checkpoint_io = GeminiCheckpointIO()
        chunks = model.chunk_manager.get_chunks(model.fp32_params)
        with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
            checkpoint_io.load_model(model, str(root), strict=True)
        expected = values.half().view(3, 2, 4)[:, rank].flatten()
        assert torch.equal(torch.cat([c.payload for c in chunks]), expected.float())
        assert torch.equal(torch.cat([c.paired_chunk.payload for c in chunks]), expected)
        assert gather.call_count == 0

        # A partial update must not rewrite the other chunks or lose prefixed diagnostics.
        untouched = chunks[2].paired_chunk.payload
        version = untouched._version
        missing, unexpected, errors = [], [], []
        shard = {"m.b": torch.ones(6), "m.extra": torch.zeros(1)}
        model._load_from_state_dict(shard, "m.", {}, True, missing, unexpected, errors)
        assert missing == ["m.a", "m.c", "m.d"]
        assert unexpected == ["m.extra"]
        assert not errors
        assert untouched._version == version
        expected = values[:8].half()
        expected[2:] = 1
        assert torch.equal(chunks[0].payload, expected.chunk(2)[rank].float())
        assert torch.equal(chunks[0].paired_chunk.payload, expected.chunk(2)[rank])

        # Strict loading reports only the key missing from every shard.
        del index.weight_map["d"]
        index.export(index_path)
        with pytest.raises(RuntimeError, match='Missing key.*: "d"\\.'):
            checkpoint_io.load_model(model, str(root), strict=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_gemini_sharded_load(tmp_path):
    """Restoring a sharded model should not gather any ZeRO chunks."""
    mp.spawn(_check_sharded_load, args=(tmp_path,), nprocs=2)
