"""Pinned LLaDA2 entries with lazy construction and HF activation checkpointing."""

import pytest
import torch
from transformers import __version__ as transformers_version

from colossalai.lazy import LazyInitContext, LazyTensor
from colossalai.shardformer import ShardConfig, ShardFormer

pytestmark = pytest.mark.skipif(transformers_version != "5.17.0", reason="Pinned Transformers 5.17.0 adapters")


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_lazy(key, monkeypatch):
    """Check initialization, deepcopy and forward against ordinary construction."""
    from colossalai.lazy.lazy_init import _MyTensor
    from tests.kit.model_zoo import model_zoo
    from tests.test_lazy.lazy_init_utils import check_lazy_init

    entry = model_zoo[f"transformers_{key}_moe"]
    with LazyInitContext(default_device="cpu"):
        model = entry[0]()
        assert all(isinstance(p, LazyTensor) for p in model.parameters())
        assert all(p._materialized_data is None for p in model.model.layers[1].mlp.experts.parameters())
    monkeypatch.setattr(_MyTensor, "_pre_op_fn", None)
    monkeypatch.setattr(LazyTensor, "_pre_op_fn", None)
    check_lazy_init(entry, default_device="cpu", check_forward=True)


@pytest.mark.parametrize("key", ["llada21", "llada22"])
def test_llada2_activation_checkpoint(key):
    """Require both decoder layers to recompute and preserve the loss and gradients."""
    from tests.kit.model_zoo import model_zoo

    factory, data, transform, criterion, _ = model_zoo[f"transformers_{key}_moe"]
    torch.manual_seed(42)
    ref, model = factory(), factory()
    model.load_state_dict(ref.state_dict(), strict=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
    calls = []
    for layer in model.model.layers:
        layer.register_forward_pre_hook(lambda module, inputs: calls.append(module))
    batch = data()
    expected = transform(ref(**batch))
    actual = transform(model(**batch))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    criterion(expected).backward()
    criterion(actual).backward()
    assert all(calls.count(layer) == 2 for layer in model.model.layers)
    reference = dict(ref.named_parameters())
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        torch.testing.assert_close(p.grad, reference[name].grad, rtol=0, atol=0, msg=name)
