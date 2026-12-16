"""Qwen3-MoE device test helpers for initialization, recomputation and checkpoint I/O."""

import torch
import torch.distributed as dist


def make_working_model(factory, initial_state, device, *, lazy=False, evidence=None):
    """Build the working model and load the same starting weights as HF eager."""
    if lazy:
        from colossalai.lazy import LazyInitContext, LazyTensor

        with LazyInitContext(default_device="cpu"):
            model = factory()
        deferred = sum(
            isinstance(parameter, LazyTensor) and parameter._materialized_data is None
            for parameter in model.parameters()
        )
        assert deferred > 0, "expected deferred parameters before materialization"
        LazyInitContext.materialize(model)
        for name, tensor in (*model.named_parameters(), *model.named_buffers()):
            assert not isinstance(tensor, LazyTensor) and not tensor.is_meta, name
        if evidence is not None:
            evidence.update(deferred_parameters=deferred, materialized_parameters=sum(1 for _ in model.parameters()))
    else:
        model = factory()
    model.load_state_dict(initial_state, strict=True)
    return model.to(device=device, dtype=torch.bfloat16).train()


def enable_gradient_checkpointing(model):
    """Use the HF non-reentrant checkpoint path on the working model."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.is_gradient_checkpointing


@torch.no_grad()
def check_model_roundtrip(booster, model, build_fresh_model, batch, checkpoint_path):
    """Read the rank-zero checkpoint into an independent, boosted replica on every rank."""
    path = str(checkpoint_path)
    booster.save_model(model, path, shard=False)
    dist.barrier()

    restored = build_fresh_model()
    source = model.unwrap()
    target = restored.unwrap()
    assert source is not target, "checkpoint loading requires a new model"
    # Ensure even weights unchanged by training must come from the checkpoint.
    for parameter in target.parameters():
        parameter.fill_(float("nan"))
    booster.load_model(restored, path, strict=True)
    expected_state = source.state_dict()
    actual_state = target.state_dict()
    assert expected_state.keys() == actual_state.keys()
    for name, expected in expected_state.items():
        torch.testing.assert_close(actual_state[name], expected, atol=0, rtol=0, msg=name)

    was_training = model.training
    try:
        model.eval()
        restored.eval()
        expected_logits = model(**batch).logits
        actual_logits = restored(**batch).logits
        assert torch.isfinite(expected_logits).all() and torch.isfinite(actual_logits).all()
        torch.testing.assert_close(actual_logits, expected_logits, atol=5e-3, rtol=5e-2)
    finally:
        model.train(was_training)
