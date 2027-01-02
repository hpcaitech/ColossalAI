import time

import pytest
from coati.distributed.reward import reward_fn
from coati.distributed.reward.reward_fn import verify_model_answer

ACC_SCORE = 10.0


def _reward(prediction, gt_answer):
    reward, _ = verify_model_answer(prediction, gt_answer, 0, ACC_SCORE, 0.0)
    return float(reward)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "prediction, gt_answer",
    [
        (r"\frac{12}{3}", r"\frac{1}{23}"),
        (r"\frac{14}{3}", r"\frac{1}{43}"),
        (r"2^{n+1}", r"2^{n}+1"),
        (r"\sqrt{2}3", r"\sqrt{23}"),
        ("12", "1, 2"),
        ("(-21)", "(-2,1)"),
    ],
)
def test_wrong_answer_is_not_paid_when_only_braces_or_commas_differ(prediction, gt_answer):
    assert _reward(prediction, gt_answer) == 0.0


@pytest.mark.cpu
@pytest.mark.parametrize(
    "prediction, gt_answer",
    [
        (r"\frac12", r"\frac{1}{2}"),
        (r"\frac ab", r"\frac{a}{b}"),
        (r"\frac{\sqrt3}2", r"\frac{\sqrt{3}}{2}"),
        (r"\sqrt[3]2", r"\sqrt[3]{2}"),
        (r"2\sqrt x", r"2\sqrt{x}"),
        (r"e^\frac12", r"e^{\frac{1}{2}}"),
        ("x^2", "x^{2}"),
        ("1{,}000", "1000"),
        (r"\text{east}", "east"),
        (r"\left( 3, \frac{\pi}{2} \right)", r"\left(3,\frac{\pi}{2}\right)"),
    ],
)
def test_correct_answer_in_other_notation_is_still_paid(prediction, gt_answer):
    assert _reward(prediction, gt_answer) == ACC_SCORE


@pytest.mark.cpu
@pytest.mark.parametrize("answer", ["\\frac{" * 1100, "\\sqrt[" * 20000])
def test_notation_check_handles_long_answers(answer, monkeypatch):
    # Skip math_verify so the time measured is the notation check alone.
    monkeypatch.setattr(reward_fn, "verify_math_representation", lambda *args: reward_fn.MATCHING_FAIL)
    start = time.perf_counter()
    reward, _ = verify_model_answer(answer, answer, 0, ACC_SCORE, 0.0)
    assert time.perf_counter() - start < 2.0
    assert float(reward) in (0.0, ACC_SCORE)
