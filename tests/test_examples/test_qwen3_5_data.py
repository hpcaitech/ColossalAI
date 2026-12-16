"""Offline checks for answer-only Qwen3.5 training data."""

import pytest

from examples.language.qwen3_5 import gsm8k_sft


def test_answer_only_batch():
    rows = [([1, 2], [3, 4, 9], "34", "first"), ([5], [6, 9], "6", "second")]
    # EOS can also be the padding token. Only the EOS in each answer contributes to loss.
    feed = gsm8k_sft.batch(rows, pad=9)
    assert feed["input_ids"].tolist() == [[1, 2, 3, 4, 9], [5, 6, 9, 9, 9]]
    assert feed["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert feed["labels"].tolist() == [[-100, -100, 3, 4, 9], [-100, 6, 9, -100, -100]]


def test_splits_reject_reused_question():
    first = [([1], [2], "2", "a")]
    other = [([3], [4], "4", "b")]
    gsm8k_sft.check_splits({"train": first, "validation": other})
    with pytest.raises(ValueError, match="test"):
        gsm8k_sft.check_splits({"train": first, "validation": other, "test": first})


def test_numeric_answers():
    assert gsm8k_sft.numeric_match(" 1,024.0\n", "1024")
    assert gsm8k_sft.numeric_match("-3", "-3")
    assert not gsm8k_sft.numeric_match("", "0")
    assert not gsm8k_sft.numeric_match("I think 5", "5")
    assert not gsm8k_sft.numeric_match("0.5", "5")


def test_gsm8k_order_and_answer_across_shards(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    class Tokenizer:
        eos_token_id = 99

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["add_generation_prompt"] and not kwargs["enable_thinking"]
            return messages[0]["content"].splitlines()[0]

        def encode(self, text, add_special_tokens):
            return [int(text)]

    root = tmp_path / "main"
    root.mkdir()
    for index in (1, 0):
        questions = [str(index * 2), str(index * 2 + 1)]
        table = pa.table({"question": questions, "answer": ["reason #### 1,000", "reason #### 20"]})
        pq.write_table(table, root / f"train-{index}.parquet")
    rows = gsm8k_sft.examples(Tokenizer(), tmp_path, "train", skip=1, count=2)
    assert rows == [([1], [20, 99], "20", "1"), ([2], [1000, 99], "1000", "2")]
    with pytest.raises(ValueError, match="Expected 4 rows"):
        gsm8k_sft.examples(Tokenizer(), tmp_path, "train", skip=1, count=4)
