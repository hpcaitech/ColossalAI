import pytest
import torch

from colossalai.inference.batch_bucket import BatchBucket
from colossalai.inference.sampler import search_tokens
from colossalai.inference.struct import Sequence


@pytest.mark.parametrize("generation_config", [{"repetition_penalty": 2.0}, {"no_repeat_ngram_size": 2}])
def test_decode_uses_request_history_after_batch_compaction(generation_config):
    bucket = BatchBucket(
        num_heads=1, head_dim=1, max_batch_size=3, max_length=8, block_size=4, kv_max_split_num=1, device="cpu"
    )
    sequences = [
        Sequence(
            request_id=token,
            prompt="",
            input_token_id=[token],
            block_size=4,
            sample_params=None,
            eos_token_id=0,
            pad_token_id=0,
        )
        for token in (1, 2, 3)
    ]
    block_tables = torch.tensor([[0, -1], [1, -1], [2, -1]], dtype=torch.int32)
    bucket.add_seqs(sequences, alloc_block_tables=block_tables)
    bucket.append_batch_tokens(torch.tensor([0, 2, 3]))
    bucket.pop_finished()

    assert bucket.get_1D_inputs().tolist() == [3, 2]
    logits = torch.tensor([[0.0, 0.0, 0.0, 10.0, 9.0], [0.0, 0.0, 10.0, 0.0, 9.0]])

    next_tokens = search_tokens(generation_config, logits, batch_token_ids=bucket.batch_token_ids)

    assert next_tokens.tolist() == [4, 4]
