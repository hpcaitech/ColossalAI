import pytest
import torch

from examples.language.gemma4.gsm8k import encode, final_answer, loss_weight, prompt_batches, prompt_ids, split_indices


def test_split_and_answer_mask():
    train, valid = split_indices(16, 8, 4, 42)
    assert (train, valid) == split_indices(16, 8, 4, 42)
    assert len(set(train + valid)) == 12

    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode())

    row = dict(question="1+2?", answer="#### 3")
    ids, labels, count = encode(Tokenizer(), row, 64)
    assert labels[:-count] == [-100] * (len(ids) - count)
    assert labels[-count:] == ids[-count:] == list(b" #### 3") + [2]
    with pytest.raises(ValueError, match="preserve"):
        encode(Tokenizer(), row, len(ids) - 1)


def test_global_gradient():
    x = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    losses = (x - torch.arange(10)) ** 2
    parts = losses.split([1, 4, 3, 2])
    gradients = []
    for rank in range(2):
        local = sum(p.mean() * loss_weight(len(p), 10, 2) for p in parts[rank::2])
        gradients.append(torch.autograd.grad(local, x, retain_graph=True)[0])
    torch.testing.assert_close(sum(gradients) / 2, torch.autograd.grad(losses.mean(), x)[0])


def test_scoring():
    assert final_answer("reasoning\n#### -1,024.00") == -1024
    assert final_answer("#### 1,2") is None
    assert final_answer("answer 42") is None
    assert final_answer("#### 42 extra") is None


def test_prompt_shards():
    class Tokenizer:
        bos_token_id, pad_token_id = 2, 0

        def encode(self, text, add_special_tokens):
            return list(text.encode())

    tok = Tokenizer()
    data = [dict(question="q" * (17 - i)) for i in range(17)]
    seen = []
    for rank in range(4):
        for indices, ids, masks in prompt_batches(tok, data, 3, rank, 4):
            assert len(set(map(len, ids))) == 1
            for i, tokens, mask in zip(indices, ids, masks, strict=True):
                assert mask == sorted(mask)
                assert [x for x, m in zip(tokens, mask) if m] == prompt_ids(tok, data[i]["question"])
                seen.append(i)
    assert sorted(seen) == list(range(len(data)))
