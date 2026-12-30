"""Shared combine arithmetic on CPU; this does not certify a fused device kernel."""

import unittest

import torch

from colossalai.moe._combine import hf_eager_combine, validate_combine_mode
from colossalai.moe.dispatcher import NCCLAllToAllDispatcher


def _hf_expert_loop(slot_outputs, indices, weights):
    """Independent installed-HF ordering: visit each global expert, then index_add."""
    result = torch.zeros_like(slot_outputs[:, 0])
    for expert in torch.unique(indices, sorted=True):
        slots, tokens = torch.where((indices == expert).T)
        contribution = slot_outputs[tokens, slots] * weights[tokens, slots, None]
        result.index_add_(0, tokens, contribution.to(result.dtype))
    return result


class TestMoECombine(unittest.TestCase):
    def test_slot_reduction_matches_repeat_interleave_backward(self):
        # In expert order the first token receives 256, 1, -256. Accumulating
        # directly into BF16 may lose the 1 before the large terms cancel.
        indices = torch.tensor([[2, 0, 1], [1, 2, 0]])
        weights = torch.ones_like(indices, dtype=torch.float32)
        inputs = torch.tensor([[1.0], [2.0]], dtype=torch.bfloat16, requires_grad=True)
        ref = inputs.detach().clone().requires_grad_()
        order = indices.flatten().argsort(stable=True)
        expected = ref.repeat_interleave(3, dim=0)[order]
        dispatcher = NCCLAllToAllDispatcher(3, local_only=True, reduce_grad_by_slot=True)
        actual = dispatcher.dispatch(inputs, indices, weights).tokens
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        upstream = inputs.new_tensor([[256], [3], [1], [4], [-256], [5]])
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(inputs.grad, ref.grad, atol=0, rtol=0)
        torch.testing.assert_close(inputs.grad, inputs.new_tensor([[1], [12]]), atol=0, rtol=0)

    def test_dispatcher_hf_eager_changes_the_rounding_regression(self):
        indices = torch.tensor([[0, 2, 1]])
        weights = torch.ones(1, 3, dtype=torch.bfloat16)
        tokens = torch.ones(1, 1, dtype=torch.bfloat16)
        # In expert order: (256 + 1) rounds to 256 before adding -256.
        expert_outputs = torch.tensor([[256.0], [1.0], [-256.0]], dtype=torch.bfloat16)
        compatibility = NCCLAllToAllDispatcher(3, local_only=True, combine_mode="hf_eager")
        dispatched = compatibility.dispatch(tokens, indices, weights)
        actual = compatibility.combine(expert_outputs, dispatched)
        torch.testing.assert_close(actual, torch.zeros_like(tokens), atol=0, rtol=0)
        self.assertEqual(len(dispatched.handle), 8)

    def test_default_fp32_dispatcher_keeps_its_original_path_and_handle(self):
        indices = torch.tensor([[0, 2, 1]])
        weights = torch.ones(1, 3, dtype=torch.bfloat16)
        tokens = torch.ones(1, 1, dtype=torch.bfloat16)
        expert_outputs = torch.tensor([[256.0], [1.0], [-256.0]], dtype=torch.bfloat16)
        for options in ({}, {"combine_mode": "fp32"}):
            with self.subTest(options=options):
                dispatcher = NCCLAllToAllDispatcher(3, local_only=True, **options)
                dispatched = dispatcher.dispatch(tokens, indices, weights)
                self.assertEqual(dispatcher.combine_mode, "fp32")
                self.assertEqual(len(dispatched.handle), 7)
                torch.testing.assert_close(
                    dispatcher.combine(expert_outputs, dispatched), torch.ones_like(tokens), atol=0, rtol=0
                )

    def test_modes_are_explicit(self):
        for mode in ("fp32", "hf_eager"):
            self.assertEqual(validate_combine_mode(mode), mode)
        for mode in ("auto", "bf16", "", None, [], 1):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "combine_mode"):
                validate_combine_mode(mode)
        with self.assertRaisesRegex(ValueError, "combine_mode"):
            NCCLAllToAllDispatcher(2, local_only=True, combine_mode="auto")

    def test_expert_order_and_each_addition_round_before_the_next(self):
        outputs = torch.tensor([[[256.0], [-256.0], [1.0]]], dtype=torch.bfloat16)
        indices = torch.tensor([[0, 2, 1]])
        weights = torch.ones(1, 3, dtype=torch.bfloat16)
        actual = hf_eager_combine(outputs, indices, weights)
        torch.testing.assert_close(actual, torch.zeros(1, 1, dtype=torch.bfloat16), atol=0, rtol=0)
        self.assertFalse(torch.equal(actual, (outputs.float() * weights.float().unsqueeze(-1)).sum(1).bfloat16()))

    def test_mixed_weight_dtype_keeps_multiplication_type_promotion(self):
        outputs = torch.tensor([[[1.125], [19.5]]], dtype=torch.bfloat16, requires_grad=True)
        indices = torch.tensor([[1, 0]])
        weights = torch.tensor([[0.12345, 0.54321]], dtype=torch.float32, requires_grad=True)
        expected_outputs = outputs.detach().clone().requires_grad_()
        expected_weights = weights.detach().clone().requires_grad_()
        actual = hf_eager_combine(outputs, indices, weights)
        expected = _hf_expert_loop(expected_outputs, indices, expected_weights)
        self.assertEqual(actual.dtype, outputs.dtype)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        upstream = torch.tensor([[0.375]], dtype=torch.bfloat16)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(outputs.grad, expected_outputs.grad, atol=0, rtol=0)
        torch.testing.assert_close(weights.grad, expected_weights.grad, atol=0, rtol=0)
        self.assertEqual(weights.grad.dtype, torch.float32)

    def test_output_and_both_gradients_match_hf_for_unique_routes(self):
        for dtype in (torch.float32, torch.bfloat16):
            for top_k in (1, 2, 8):
                for weight_dtype in (dtype, torch.float32):
                    with self.subTest(dtype=dtype, top_k=top_k, weight_dtype=weight_dtype):
                        generator = torch.Generator().manual_seed(931 + top_k)
                        indices = torch.stack([torch.randperm(11, generator=generator)[:top_k] for _ in range(5)])
                        outputs = torch.randn(5, top_k, 7, generator=generator).to(dtype).requires_grad_()
                        weights = torch.randn(5, top_k, generator=generator).to(weight_dtype).requires_grad_()
                        reference_outputs = outputs.detach().clone().requires_grad_()
                        reference_weights = weights.detach().clone().requires_grad_()
                        upstream = torch.randn(5, 7, generator=generator).to(dtype)
                        actual = hf_eager_combine(outputs, indices, weights)
                        expected = _hf_expert_loop(reference_outputs, indices, reference_weights)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        actual.backward(upstream)
                        expected.backward(upstream)
                        torch.testing.assert_close(outputs.grad, reference_outputs.grad, atol=0, rtol=0)
                        torch.testing.assert_close(weights.grad, reference_weights.grad, atol=0, rtol=0)

    def test_duplicate_experts_keep_slot_order_within_equal_ids(self):
        # Equal ids retain slots 0, 2, 3; expert 2 is added last.
        outputs = torch.tensor([[[256.0], [2.0], [1.0], [-256.0]]], dtype=torch.bfloat16)
        indices = torch.tensor([[1, 2, 1, 1]])
        weights = torch.ones(1, 4, dtype=torch.bfloat16)
        torch.testing.assert_close(
            hf_eager_combine(outputs, indices, weights), torch.tensor([[2.0]], dtype=torch.bfloat16), atol=0, rtol=0
        )

    def test_empty_tokens_remain_connected_to_both_gradient_inputs(self):
        outputs = torch.empty(0, 8, 3, dtype=torch.bfloat16, requires_grad=True)
        indices = torch.empty(0, 8, dtype=torch.int64)
        weights = torch.empty(0, 8, dtype=torch.float32, requires_grad=True)
        actual = hf_eager_combine(outputs, indices, weights)
        self.assertEqual(actual.shape, (0, 3))
        actual.sum().backward()
        self.assertIsNotNone(outputs.grad)
        self.assertIsNotNone(weights.grad)
        self.assertEqual(outputs.grad.shape, outputs.shape)
        self.assertEqual(weights.grad.shape, weights.shape)

    def test_noncontiguous_inputs_and_large_global_ids(self):
        outputs = torch.arange(48, dtype=torch.float32).view(3, 4, 4).transpose(0, 1)
        indices = torch.tensor([[2**40, 1, 7, 9], [1, 7, 9, 2**40], [7, 9, 2**40, 1]]).T
        weights = torch.arange(12, dtype=torch.float32).view(3, 4).T / 8
        self.assertFalse(outputs.is_contiguous())
        self.assertFalse(indices.is_contiguous())
        torch.testing.assert_close(
            hf_eager_combine(outputs, indices, weights), _hf_expert_loop(outputs, indices, weights), atol=0, rtol=0
        )

    def test_float64_gradcheck(self):
        generator = torch.Generator().manual_seed(41)
        outputs = torch.randn(2, 3, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(2, 3, generator=generator, dtype=torch.float64, requires_grad=True)
        indices = torch.tensor([[3, 1, 1], [1, 3, 2]])
        self.assertTrue(torch.autograd.gradcheck(lambda x, p: hf_eager_combine(x, indices, p), (outputs, weights)))

    def test_dispatcher_preserves_token_and_probability_gradients(self):
        indices = torch.tensor([[3, 0], [1, 3], [0, 2]])
        tokens = (torch.arange(12, dtype=torch.float64).reshape(3, 4) / 16).requires_grad_()
        weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]], dtype=torch.float64, requires_grad=True)
        reference_tokens = tokens.detach().clone().requires_grad_()
        reference_weights = weights.detach().clone().requires_grad_()
        dispatcher = NCCLAllToAllDispatcher(4, local_only=True, combine_mode="hf_eager")
        dispatched = dispatcher.dispatch(tokens, indices, weights)
        factors = torch.arange(1, 5).repeat_interleave(dispatched.tokens_per_expert)[:, None]
        actual = dispatcher.combine(dispatched.tokens.square() * factors, dispatched)
        expected_slots = reference_tokens[:, None, :].square() * (indices + 1).unsqueeze(-1)
        expected = _hf_expert_loop(expected_slots, indices, reference_weights)
        upstream = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 13
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(tokens.grad, reference_tokens.grad, atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(weights.grad, reference_weights.grad, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
