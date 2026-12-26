"""The benchmark keeps TorchDispatch/operator formulas without module-hierarchy hooks."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.modules.module as module_hooks
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode
from torch.utils.module_tracker import ModuleTracker

from tests.kit.benchmark.config.model import BenchmarkSpec
from tests.kit.benchmark.metrics import compute
from tests.kit.benchmark.runner import counting


def _hook_snapshot():
    return {
        name: tuple(getattr(module_hooks, name))
        for name in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    }


class _AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(8, 24, bias=False)
        self.proj = nn.Linear(8, 8, bias=False)

    def forward(self, value):
        batch, seq, _ = value.shape
        q, k, v = self.qkv(value).reshape(batch, seq, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind(0)
        attended = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(attended.transpose(1, 2).reshape(batch, seq, 8))


class _TrainingModel(nn.Module):
    def __init__(self, checkpointed):
        super().__init__()
        self.block = _AttentionBlock()
        self.head = nn.Linear(8, 3, bias=False)
        self.checkpointed = checkpointed

    def forward(self, value):
        if self.checkpointed:
            value = checkpoint(self.block, value, use_reentrant=False, preserve_rng_state=False)
        else:
            value = self.block(value)
        return self.head(value).square().mean()


@dataclass
class _TrainingResult:
    loss: torch.Tensor
    gradients: dict
    weights: dict
    hooks: dict


def _training_step(checkpointed, device="cpu"):
    # Initialise on CPU so the same weights/inputs are used by both counter paths.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1024)
        model = _TrainingModel(checkpointed).to(device)
        value = torch.randn(2, 4, 8).to(device).requires_grad_()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    results = []

    def step():
        hooks = _hook_snapshot()
        loss = model(value)
        loss.backward()
        gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
        gradients["input"] = value.grad.detach().clone()
        optimizer.step()
        results.append(
            _TrainingResult(
                loss.detach().clone(),
                gradients,
                {name: parameter.detach().clone() for name, parameter in model.named_parameters()},
                hooks,
            )
        )

    return step, results


def _legacy_count(step, formulas=None):
    """The previous full counter, used as an independent reference on real tensors."""
    counter = counting._FlopCounter(
        display=False,
        custom_mapping={**counting._KERNEL_ATTENTION, **counting.builtin_flop_formulas(), **(formulas or {})},
    )
    attention = counting.AttentionCounter(compute=True, counter=counter)
    with counter, attention.patched():
        step()
    return counter, attention


def _capture_counters(monkeypatch):
    counters, attentions = [], []
    original_counter, original_attention = counting._FlopCounter, counting.AttentionCounter

    def make_counter(*args, **kwargs):
        counter = original_counter(*args, **kwargs)
        counters.append(counter)
        return counter

    def make_attention(*args, **kwargs):
        attention = original_attention(*args, **kwargs)
        attentions.append(attention)
        return attention

    monkeypatch.setattr(counting, "_FlopCounter", make_counter)
    monkeypatch.setattr(counting, "AttentionCounter", make_attention)
    return counters, attentions


@pytest.mark.parametrize("checkpointed", [False, True], ids=["normal", "checkpointed"])
def test_device_count_preserves_global_per_operator_counts_and_training(monkeypatch, checkpointed):
    before = _hook_snapshot()
    legacy_step, legacy_results = _training_step(checkpointed)
    legacy, legacy_attention = _legacy_count(legacy_step)
    assert _hook_snapshot() == before
    # Prove that this fixture exercises the hooks that the benchmark must avoid.
    assert len(legacy_results[0].hooks["_global_forward_pre_hooks"]) == len(before["_global_forward_pre_hooks"]) + 1
    assert len(legacy_results[0].hooks["_global_forward_hooks"]) == len(before["_global_forward_hooks"]) + 1

    counters, attentions = _capture_counters(monkeypatch)
    step, results = _training_step(checkpointed)
    counted = counting.count_on_device(step, {})
    assert len(counters) == len(attentions) == len(results) == 1
    counter, attention = counters[0], attentions[0]
    assert results[0].hooks == before
    assert _hook_snapshot() == before
    assert set(counter.get_flop_counts()) == {"Global"}
    assert counter.get_flop_counts()["Global"] == legacy.get_flop_counts()["Global"]
    assert counter.get_total_flops() == legacy.get_total_flops() > 0
    assert attention.flops == legacy_attention.flops > 0
    assert counted == (legacy.get_total_flops() + legacy_attention.flops, legacy_attention.unseen_masks)
    torch.testing.assert_close(results[0].loss, legacy_results[0].loss, rtol=0, atol=0)
    for field in ("gradients", "weights"):
        actual, expected = getattr(results[0], field), getattr(legacy_results[0], field)
        assert actual.keys() == expected.keys()
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_device_counter_never_enters_module_tracker_or_installs_multigrad_hooks(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("benchmark must not register ModuleTracker/autograd hierarchy hooks")

    monkeypatch.setattr(ModuleTracker, "__enter__", forbidden)
    # ModuleTracker imports this function locally; cover that entry point too.
    monkeypatch.setattr(torch.utils.module_tracker, "register_multi_grad_hook", forbidden)
    step, _ = _training_step(checkpointed=True)
    flops, unseen = counting.count_on_device(step, {})
    assert flops > 0 and unseen == 0


def test_checkpoint_recomputation_is_included_in_device_hardware_flops(monkeypatch):
    _, attentions = _capture_counters(monkeypatch)
    ordinary, _ = _training_step(checkpointed=False)
    checkpointed, _ = _training_step(checkpointed=True)
    ordinary_flops, ordinary_unseen = counting.count_on_device(ordinary, {})
    checkpointed_flops, checkpointed_unseen = counting.count_on_device(checkpointed, {})
    assert ordinary_unseen == checkpointed_unseen == 0
    # Check AttentionCounter independently of the dispatch backend's SDPA decomposition.
    assert attentions[0].flops == 3 * 2 * 2 * 2 * (4 * 4 // 2) * (4 + 4)
    assert attentions[1].flops > attentions[0].flops
    assert checkpointed_flops > ordinary_flops


@pytest.mark.parametrize("recompute", [False, True], ids=["normal", "checkpointed"])
def test_meta_count_uses_global_only_counter_and_preserves_per_operator_counts(monkeypatch, recompute):
    if recompute and not compute.recompute_countable():
        pytest.skip("this Torch runtime cannot recompute on the meta device")
    before = _hook_snapshot()
    observed = []
    legacy_counters = []

    def legacy_counter(mapping):
        counter = FlopCounterMode(display=False, custom_mapping=mapping)
        legacy_counters.append(counter)
        return counter

    def loss(model, batch):
        observed.append(_hook_snapshot())
        return model(batch["value"])

    spec = BenchmarkSpec(
        models={"tiny": lambda: _TrainingModel(False)},
        batch_fn=lambda model, micro_batch, seq_len, generator: {
            "value": torch.randn(micro_batch, seq_len, 8, generator=generator, requires_grad=True)
        },
        tokens_fn=lambda batch: batch["value"].shape[0] * batch["value"].shape[1],
        loss_fn=loss,
        checkpointing_fn=lambda model, preserve_rng_state: setattr(model, "checkpointed", True),
    )
    with monkeypatch.context() as reference_patch:
        reference_patch.setattr(compute, "_global_flop_counter", legacy_counter)
        expected = compute.count_flops(spec, "tiny", seq_len=4, micro_batch=2, recompute=recompute)
    assert _hook_snapshot() == before
    assert len(observed[0]["_global_forward_pre_hooks"]) == len(before["_global_forward_pre_hooks"]) + 1
    counters, attentions = _capture_counters(monkeypatch)
    monkeypatch.setattr(compute, "AttentionCounter", counting.AttentionCounter)
    actual = compute.count_flops(spec, "tiny", seq_len=4, micro_batch=2, recompute=recompute)
    assert actual == expected and actual["per_token"] > 0
    assert observed[1] == before and _hook_snapshot() == before
    assert len(counters) == len(attentions) == 1
    assert counters[0].get_flop_counts() == {"Global": legacy_counters[0].get_flop_counts()["Global"]}


@pytest.mark.parametrize("failure_phase", ["forward", "backward"])
def test_device_counter_exception_restores_dispatch_attention_and_module_hooks(monkeypatch, failure_phase):
    before = _hook_snapshot()
    sdpa = nn.functional.scaled_dot_product_attention
    try:
        from transformers.modeling_utils import AttentionInterface
    except ImportError:
        AttentionInterface = None
    hf_sdpa = AttentionInterface._global_mapping["sdpa"] if AttentionInterface is not None else None
    counters, attentions = _capture_counters(monkeypatch)
    outside = FlopCounterMode(display=False)
    q = torch.randn(1, 1, 4, 2, requires_grad=True)

    class ExpectedError(RuntimeError):
        pass

    def fail():
        assert _hook_snapshot() == enclosing_hooks
        assert nn.functional.scaled_dot_product_attention is not sdpa
        if AttentionInterface is not None:
            assert AttentionInterface._global_mapping["sdpa"] is not hf_sdpa
        output = nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        if failure_phase == "backward":

            def fail_backward(grad):
                raise ExpectedError("during backward")

            output.register_hook(fail_backward)
            output.sum().backward()
        raise ExpectedError("during forward")

    with outside:
        enclosing_hooks = _hook_snapshot()
        with pytest.raises(ExpectedError, match=f"during {failure_phase}"):
            counting.count_on_device(fail, {})
        assert nn.functional.scaled_dot_product_attention is sdpa
        if AttentionInterface is not None:
            assert AttentionInterface._global_mapping["sdpa"] is hf_sdpa
        assert _hook_snapshot() == enclosing_hooks
        # A still-active enclosing counter must receive the next operation.
        before_mm = outside.get_flop_counts().get("Global", {}).get(torch.ops.aten.mm, 0)
        torch.ones(3, 5) @ torch.ones(5, 7)
        assert outside.get_flop_counts()["Global"][torch.ops.aten.mm] - before_mm == 210
    assert _hook_snapshot() == before
    frozen = counters[0].get_flop_counts()
    torch.ones(3, 5) @ torch.ones(5, 7)
    assert counters[0].get_flop_counts() == frozen
    assert len(attentions) == 1


def test_custom_formula_overrides_registry_and_receives_real_shapes(monkeypatch):
    calls = []

    def custom_mm(left, right, *, out_shape=None):
        calls.append((tuple(left), tuple(right), tuple(out_shape)))
        return 137

    counters, _ = _capture_counters(monkeypatch)
    assert counting.count_on_device(lambda: torch.ones(3, 5) @ torch.ones(5, 7), {torch.ops.aten.mm: custom_mm}) == (
        137,
        0,
    )
    assert calls == [((3, 5), (5, 7), (3, 7))]
    assert counters[0].get_flop_counts() == {"Global": {torch.ops.aten.mm: 137}}


def test_custom_raw_formula_keeps_tensor_protocol():
    calls = []

    def raw_mm(left, right, *, out_val):
        assert all(isinstance(value, torch.Tensor) for value in (left, right, out_val))
        calls.append((left.shape, right.shape, out_val.shape))
        return 139

    raw_mm._get_raw = True
    assert counting.count_on_device(lambda: torch.ones(3, 5) @ torch.ones(5, 7), {torch.ops.aten.mm: raw_mm}) == (
        139,
        0,
    )
    assert calls == [((3, 5), (5, 7), (3, 7))]


def test_incompatible_counter_protocol_fails_before_running_step(monkeypatch):
    def incompatible_counter(**kwargs):
        counter = FlopCounterMode(**kwargs)
        counter.mod_tracker = object()
        return counter

    executed = []
    before = _hook_snapshot()
    sdpa = nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(counting, "_FlopCounter", incompatible_counter)
    with pytest.raises(RuntimeError, match="Global FLOP counting"):
        counting.count_on_device(lambda: executed.append(True), {})
    assert executed == []
    assert _hook_snapshot() == before
    assert nn.functional.scaled_dot_product_attention is sdpa


def test_new_upstream_tracker_requirement_fails_instead_of_returning_partial_count(monkeypatch):
    class FutureCounter(counting._FlopCounter):
        def _count_flops(self, func_packet, out, args, kwargs):
            self.mod_tracker.future_required_state
            return super()._count_flops(func_packet, out, args, kwargs)

    before = _hook_snapshot()
    sdpa = nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(counting, "_FlopCounter", FutureCounter)
    with pytest.raises(RuntimeError, match="unsupported tracker attribute 'future_required_state'"):
        counting.count_on_device(lambda: torch.ones(3, 5) @ torch.ones(5, 7), {})
    assert _hook_snapshot() == before
    assert nn.functional.scaled_dot_product_attention is sdpa


def _masked_attention_step():
    q = torch.randn(1, 2, 4, 3, requires_grad=True)
    mask = torch.ones(4, 4, dtype=torch.bool).tril()
    return lambda: nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask).sum().backward()


def test_mask_reporting_and_attention_counts_match_legacy(monkeypatch):
    legacy, legacy_attention = _legacy_count(_masked_attention_step())
    counters, attentions = _capture_counters(monkeypatch)
    total, unseen = counting.count_on_device(_masked_attention_step(), {})
    # The tensor mask is intentionally not inspected: 2*batch*heads*q*k*(d+d), three times for training.
    assert attentions[0].flops == legacy_attention.flops == 3 * 2 * 1 * 2 * 4 * 4 * (3 + 3)
    assert unseen == legacy_attention.unseen_masks == 1
    assert total == legacy.get_total_flops() + legacy_attention.flops
    assert counters[0].get_flop_counts() == {"Global": legacy.get_flop_counts()["Global"]}


@pytest.mark.parametrize("workload", ["causal_model", "tensor_mask"])
def test_independent_total_formula_without_sdpa_decomposition_double_count(monkeypatch, workload):
    counters, attentions = _capture_counters(monkeypatch)
    if workload == "causal_model":
        step, _ = _training_step(checkpointed=False)
        # All inputs require gradients. Weight matmuls cost 6*tokens*parameters.
        expected_attention = 3 * 2 * 2 * 2 * (4 * 4 // 2) * (4 + 4)
        expected = 6 * 8 * (8 * 24 + 8 * 8 + 8 * 3) + expected_attention
    else:
        step = _masked_attention_step()
        expected_attention = expected = 3 * 2 * 1 * 2 * 4 * 4 * (3 + 3)
    total, _ = counting.count_on_device(step, {})
    assert attentions[0].flops == expected_attention
    assert total == expected
    if workload == "tensor_mask":
        assert counters[0].get_total_flops() == 0


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("checkpointed", [False, True], ids=["normal", "checkpointed"])
def test_global_count_on_available_native_accelerator(monkeypatch, device, checkpointed):
    if device == "npu" and not hasattr(torch, "npu"):
        pytest.importorskip("torch_npu", reason="native NPU extension is unavailable")
    backend = getattr(torch, device, None)
    if backend is None or not backend.is_available():
        pytest.skip(f"native {device} runtime/device is unavailable")
    legacy_step, legacy_results = _training_step(checkpointed, device)
    legacy, attention = _legacy_count(legacy_step)
    counters, _ = _capture_counters(monkeypatch)
    step, results = _training_step(checkpointed, device)
    before = _hook_snapshot()
    assert counting.count_on_device(step, {}) == (legacy.get_total_flops() + attention.flops, attention.unseen_masks)
    assert counters[0].get_flop_counts() == {"Global": legacy.get_flop_counts()["Global"]}
    assert results[0].hooks == before and _hook_snapshot() == before
    # Use PyTorch's dtype-specific numerical defaults for native kernels.
    # FLOPs, operator maps, hooks and CPU training checks above remain exact.
    torch.testing.assert_close(results[0].loss, legacy_results[0].loss)
    for field in ("gradients", "weights"):
        actual, expected = getattr(results[0], field), getattr(legacy_results[0], field)
        assert actual.keys() == expected.keys()
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name])


def test_global_tracker_preserves_nested_pausing_and_restores_it_after_exception():
    before = _hook_snapshot()
    counter = counting._global_flop_counter({})
    left, right = torch.ones(3, 5), torch.ones(5, 7)
    with counter:
        assert _hook_snapshot() == before
        left @ right
        with pytest.raises(RuntimeError, match="inside pause"):
            with counter.paused():
                left @ right
                with counter.paused():
                    left @ right
                raise RuntimeError("inside pause")
        left @ right
    assert counter.get_total_flops() == 420
    assert counter.get_flop_counts() == {"Global": {torch.ops.aten.mm: 420}}
    assert _hook_snapshot() == before
