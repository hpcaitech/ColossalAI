"""Small-metadata audit of the first real CloudRobo training update."""

import hashlib
import json
import pickle
from pathlib import Path

import torch

# The digest prefix and logical row-major bytes are identical to the original
# whole-tensor implementation, but transfers and host buffers stay bounded.
_DIGEST_CHUNK_BYTES = 4 * 1024 * 1024


def _update_tensor_bytes(digest, value):
    if value.layout != torch.strided:
        raise TypeError("Audit supports strided tensors only")
    value = value.detach()
    if value.is_contiguous():
        flat = value.reshape(-1)
        elements = max(1, _DIGEST_CHUNK_BYTES // value.element_size())
        for offset in range(0, flat.numel(), elements):
            chunk = flat[offset : offset + elements].to("cpu").contiguous()
            digest.update(chunk.view(torch.uint8).numpy().tobytes())
    else:
        # select() returns a view; recurse until each contiguous run can be
        # processed without making a full contiguous copy of the tensor.
        for index in range(value.shape[0]):
            _update_tensor_bytes(digest, value.select(0, index))


def _tensor_digest(value):
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    _update_tensor_bytes(digest, value)
    return digest.hexdigest()


def _tensor_list_digest(values):
    """Hash concatenated flat tensors as one tensor without concatenating them."""
    values = list(values)
    if not values or any(not torch.is_tensor(value) for value in values):
        raise ValueError("A nonempty tensor list is required")
    dtype = values[0].dtype
    if any(value.dtype != dtype for value in values):
        raise ValueError("Tensor-list digest requires a common dtype")
    digest = hashlib.sha256()
    digest.update(str(dtype).encode())
    digest.update(str((sum(value.numel() for value in values),)).encode())
    for value in values:
        _update_tensor_bytes(digest, value)
    return digest.hexdigest()


def digest_tensor_mapping(values):
    """Hash named tensors or lists; call before step for reduced gradients."""
    return {
        name: (_tensor_digest(value) if torch.is_tensor(value) else _tensor_list_digest(value))
        for name, value in sorted(values.items())
    }


def write_final_state(model, masters, optimizer, output, *, rank, step, reduced_gradients=None):
    """Write local trainable weights and Adam state after timed training.

    masters maps stable local shard identifiers to the actual FP32 Adam
    parameters. Different ZeRO implementations can have different shard
    layouts, so identifiers and hashes alone do not imply equivalent layouts.
    reduced_gradients, if supplied, must be digests captured before step.
    """
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not parameters or not masters:
        raise ValueError("Final-state audit requires trainable weights and FP32 master shards")
    states = {}
    for name, master in sorted(masters.items()):
        if master.dtype != torch.float32:
            raise ValueError("Final-state master is not FP32: " + name)
        state = optimizer.state.get(master)
        if not state or any(key not in state for key in ("exp_avg", "exp_avg_sq", "step")):
            raise RuntimeError("Missing Adam state for master: " + name)
        item = {"master": _tensor_digest(master)}
        for key in ("exp_avg", "exp_avg_sq"):
            item[key] = _tensor_digest(state[key])
        value = state["step"]
        if torch.is_tensor(value):
            if value.numel() != 1:
                raise ValueError("Adam step must be scalar: " + name)
            value = value.item()
        item["step"] = value
        states[name] = item
    result = dict(
        step=step,
        rank=rank,
        updated_weights=digest_tensor_mapping(parameters),
        masters=states,
        reduced_gradients=reduced_gradients,
    )
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / f"final-state-rank{rank}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


def _sample_hash(sample):
    digest = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            digest.update(b"tensor:")
            digest.update(_tensor_digest(value).encode())
        elif isinstance(value, dict):
            digest.update(b"dict:")
            for key in sorted(value):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(b"list:" if isinstance(value, list) else b"tuple:")
            for item in value:
                visit(item)
        else:
            digest.update(type(value).__name__.encode() + b":" + repr(value).encode())

    visit(sample)
    return digest.hexdigest()


class FirstStepAudit:
    def __init__(self, model, output, *, all_parameters=False, rank=0):
        self.output = Path(output)
        self.all_parameters = all_parameters
        self.rank = rank
        self.parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.gradients = {}
        self.seen_input = False
        self.sample = None
        self.rng = None
        self.handles = [p.register_hook(self._hook(name)) for name, p in self.parameters.items()]

    def _hook(self, name):
        def save(grad):
            if not self.seen_input:
                raise RuntimeError("Gradient was produced before the audit input was recorded")
            if name in self.gradients:
                raise RuntimeError("Repeated gradient hook in first-step audit: " + name)
            self.gradients[name] = _tensor_digest(grad)
            return None

        return save

    def record_input(self, sample):
        if self.seen_input:
            return
        import random

        import numpy as np

        self.sample = dict(
            sha256=_sample_hash(sample),
            window_index=sample["window_index"].tolist(),
            sample_position=sample["sample_position"].tolist(),
        )
        self.rng = dict(
            torch_cpu=_tensor_digest(torch.get_rng_state()),
            torch_npu=_tensor_digest(torch.npu.get_rng_state()),
            python=hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
            numpy=hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
        )
        self.seen_input = True

    def finish(self):
        self.output.mkdir(parents=True, exist_ok=True)
        # Capture representative updated weights; each digest covers a whole
        # tensor, but do not copy full checkpoints or write gradient payloads.
        selected = [
            n
            for n in sorted(self.parameters)
            if self.all_parameters
            or (
                n.startswith("history_conditioning.")
                or n.startswith("proprio_encoder.")
                or n.startswith("mot.mixtures.action.head.")
                or n.startswith("aux_action.")
            )
        ]
        weights = {n: _tensor_digest(self.parameters[n]) for n in selected}
        result = dict(
            sample=self.sample,
            rng=self.rng,
            gradients=self.gradients,
            updated_weights=weights,
            parameter_count=len(self.parameters),
        )
        (self.output / f"first-step-rank{self.rank}.json").write_text(json.dumps(result, sort_keys=True) + "\n")
        for handle in self.handles:
            handle.remove()
