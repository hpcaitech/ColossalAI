import pytest
import torch
import torch.distributed as dist

import colossalai
import colossalai.zero.gemini.gemini_ddp as gemini_ddp_module
from colossalai.testing import rerun_if_address_is_in_use, spawn
from colossalai.zero import GeminiDDP
from colossalai.zero.gemini.chunk import search_chunk_configuration


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(4)])


def _count_chunk_gathers(model, state_dict):
    calls = []
    original = gemini_ddp_module.get_temp_total_chunk_on_cuda

    def counting(chunk, *args, **kwargs):
        calls.append(chunk)
        return original(chunk, *args, **kwargs)

    gemini_ddp_module.get_temp_total_chunk_on_cuda = counting
    try:
        model.load_state_dict(state_dict, strict=False)
    finally:
        gemini_ddp_module.get_temp_total_chunk_on_cuda = original
    return len(calls)


def _run(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port, backend="nccl")
    torch.cuda.set_device(rank)
    torch.manual_seed(0)
    model = _TinyModel().cuda()
    config, *_ = search_chunk_configuration(model, search_range_m=1, search_interval=100)
    config[world_size]["chunk_size"] = 4000
    config[world_size]["keep_gathered"] = False
    model = GeminiDDP(model, config, placement_policy="static", shard_param_frac=1.0, pin_memory=False)

    num_chunks = len(model.chunk_manager.get_chunks(model.fp16_params))
    assert num_chunks > 1, "test needs multiple chunks to observe skipped gathers"

    full_state = model.state_dict(only_rank_0=False)
    one_key = sorted(full_state)[0]
    subset = {one_key: full_state[one_key].clone()}

    gathers = _count_chunk_gathers(model, subset)
    assert gathers == 1, f"expected 1 chunk gather for one parameter, got {gathers}/{num_chunks}"

    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(subset, strict=True)


@pytest.mark.dist
@rerun_if_address_is_in_use()
def test_load_state_dict_skips_unrelated_chunks():
    spawn(_run, nprocs=2)
