"""Check model checkpoint I/O and, separately, exact ZeRO-1 AdamW resume."""

import json
from pathlib import Path

import torch
import torch.distributed as dist


def _equal(actual, expected, label):
    assert actual.device == expected.device, label
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    if expected.is_floating_point():
        assert torch.isfinite(expected).all(), label
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda why: f"{label}: {why}")


def _check_working_state(model, restored):
    actual = restored.unwrap().state_dict()
    expected = model.unwrap().state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        _equal(actual[name], tensor, f"model/{name}")
    return len(expected)


def check_model_roundtrip(booster, model, fresh, batch, directory, evidence):
    """Check strict model loading and fixed logits independently of optimizer I/O."""
    path = str(Path(directory) / "model")
    evidence.update(
        model_checkpoint=path,
        working_parameter_names=[name for name, _ in model.unwrap().named_parameters()],
        phase="save_model",
    )
    booster.save_model(model, path, shard=True, use_safetensors=True)
    dist.barrier()
    index = json.loads((Path(path) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(model.unwrap().state_dict()), "checkpoint must match persistent model state"
    evidence["indexed_tensors"] = len(index["weight_map"])
    restored = fresh()
    new_booster, new_model, _ = restored
    assert new_model.unwrap() is not model.unwrap()
    # Make a no-op loader observable even for parameters unchanged by training.
    with torch.no_grad():
        for parameter in new_model.parameters():
            parameter.fill_(float("nan"))
    evidence["phase"] = "load_model_strict"
    new_booster.load_model(new_model, path, strict=True)
    evidence["working_tensors_checked"] = _check_working_state(model, new_model)
    training, new_training = model.training, new_model.training
    try:
        model.eval()
        new_model.eval()
        with torch.no_grad():
            expected = model(**batch).logits.float()
            actual = new_model(**batch).logits.float()
        assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
        evidence["logits_max_abs"] = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-2)
    finally:
        model.train(training)
        new_model.train(new_training)
    evidence["phase"] = "model_restored"
    return restored


def assert_zero1_state_equal(model, optimizer, new_model, new_optimizer, evidence):
    """Compare full working state and this rank's FP32 master and Adam state by name."""
    evidence["working_tensors_checked"] = _check_working_state(model, new_model)
    params = dict(model.unwrap().named_parameters())
    restored = dict(new_model.unwrap().named_parameters())
    assert params.keys() == restored.keys()
    assert type(optimizer.optim) is type(new_optimizer.optim) is torch.optim.AdamW
    source_groups, target_groups = optimizer.optim.param_groups, new_optimizer.optim.param_groups
    assert len(source_groups) == len(target_groups)
    parameter_names = {id(optimizer.working_to_master_param[id(p)]): name for name, p in params.items()}
    restored_names = {id(new_optimizer.working_to_master_param[id(p)]): name for name, p in restored.items()}
    for source_group, target_group in zip(source_groups, target_groups):
        assert {k: v for k, v in source_group.items() if k != "params"} == {
            k: v for k, v in target_group.items() if k != "params"
        }
        assert [parameter_names[id(p)] for p in source_group["params"]] == [
            restored_names[id(p)] for p in target_group["params"]
        ]
    checked = 0
    for name, working in params.items():
        master = optimizer.working_to_master_param[id(working)]
        loaded = new_optimizer.working_to_master_param[id(restored[name])]
        world = optimizer.pid_to_grad_store[id(working)].world_size
        assert master.shape == ((working.numel() + world - 1) // world,), name
        assert master.dtype == torch.float32 and master.data_ptr() != loaded.data_ptr(), name
        _equal(loaded, master, f"FP32 master/{name}")
        state = optimizer.optim.state[master]
        loaded_state = new_optimizer.optim.state[loaded]
        assert state.keys() == loaded_state.keys() == {"step", "exp_avg", "exp_avg_sq"}, name
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key].shape == master.shape and state[key].dtype == torch.float32, (name, key)
        for key in state:
            _equal(loaded_state[key], state[key], f"AdamW/{name}/{key}")
        checked += 1
    assert checked > 0
    evidence.update(master_shards_checked=checked, adam_states_checked=checked)


def check_optimizer_roundtrip(booster, model, optimizer, restored, directory, evidence):
    """After strict model loading, independently restore the optimizer and FP32 masters."""
    new_booster, new_model, new_optimizer = restored
    assert new_optimizer is not optimizer and not new_optimizer.optim.state
    # Loading BF16 model weights alone cannot restore the low bits of a trained FP32 master.
    # Retain one such coordinate so a missing master in the optimizer file cannot pass unnoticed.
    target_params = dict(new_model.unwrap().named_parameters())
    witness = None
    for name, param in model.unwrap().named_parameters():
        trained = optimizer.working_to_master_param[id(param)].detach().cpu()
        model_only = new_optimizer.working_to_master_param[id(target_params[name])].detach().cpu()
        _equal(model_only, trained.to(torch.bfloat16).float(), f"model-only FP32 master/{name}")
        error = (trained - model_only).abs()
        index = error.argmax().item()
        if error[index] > 0:
            witness = dict(
                parameter=name, local_index=index, trained=trained[index].item(), model_only=model_only[index].item()
            )
            break
    assert witness is not None, "fixture must distinguish trained FP32 masters from BF16 checkpoint weights"
    path = str(Path(directory) / "optimizer")
    evidence.update(optimizer_checkpoint=path, master_witness=witness, phase="save_optimizer")
    booster.save_optimizer(optimizer, path, shard=True)
    dist.barrier()
    evidence["phase"] = "load_optimizer"
    new_booster.load_optimizer(new_optimizer, path)
    evidence["phase"] = "compare_restored_optimizer"
    assert_zero1_state_equal(model, optimizer, new_model, new_optimizer, evidence)
    actual_master = new_optimizer.working_to_master_param[id(target_params[witness["parameter"]])]
    witness["restored"] = actual_master.flatten()[witness["local_index"]].item()
    evidence["phase"] = "optimizer_restored"
