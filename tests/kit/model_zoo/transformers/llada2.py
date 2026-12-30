"""Pinned LLaDA2 block-diffusion entries. Load snapshot code only at construction."""

from functools import partial
from operator import itemgetter

import torch
import torch.nn.functional as F
from torch import nn
from transformers import __version__

from colossalai.nn.diffusion import prepare_block_diffusion_inputs, sample_masked_tokens
from colossalai.shardformer.modeling.llada2_moe import convert_llada2_moe, get_llada2_model_class
from tests.kit.numerics import NumericsSpec, Routers, TokenLoss
from tests.kit.remote_models import build_remote_model, load_remote_classes, tiny_config

from ..registry import ModelAttribute, model_zoo

__all__ = []


class _OfficialExperts(nn.Module):
    """Expose packed parameters to the judge while running the original per-expert HF MLP."""

    def __init__(self, experts):
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in experts])
        )
        self.down_proj = nn.Parameter(torch.stack([e.down_proj.weight for e in experts]))
        # Keep the sample MLP outside the parameter tree. Every weight is supplied by functional_call.
        self._template = (experts[0].to("meta"),)

    def __len__(self):
        return len(self.down_proj)

    def __getitem__(self, index):
        gate, up = self.gate_up_proj[index].chunk(2)
        weights = {"gate_proj.weight": gate, "up_proj.weight": up, "down_proj.weight": self.down_proj[index]}

        def run(x):
            result = torch.func.functional_call(self._template[0], weights, (x,), strict=True)
            # HF scatters into empty_like(x). Autocast can return BF16 from linear
            # while the residual stream stays FP32. Widen before indexed assignment.
            return result.to(x.dtype)

        return run


def _model(key, reference=False):
    config = tiny_config(key)
    if key == "llada22":
        config.expert_capacity = 3  # keep block filtering active before token top-2
    if reference:
        model = build_remote_model(key, adapted=False, config=config)
        block = model.model.layers[1].mlp
        block.experts = _OfficialExperts(block.experts)
        return model
    _, _, original = load_remote_classes(key)
    return convert_llada2_moe(get_llada2_model_class(original)(config), local_only=True)


def _batch():
    ids = torch.randint(5, 128, (2, 8))
    target = torch.ones_like(ids, dtype=torch.bool)
    target[:, :2] = False
    # Always supervise at least one token, with different counts across micro-batches.
    draw = torch.rand(ids.shape)
    draw[:, 2] = 0
    batch = sample_masked_tokens(ids, 2, target_mask=target, timesteps=torch.tensor([0.5, 0.8]), mask_random=draw)
    inputs = prepare_block_diffusion_inputs(batch, 4)
    inputs["labels"] = torch.cat([batch.labels, torch.full_like(batch.labels, -100)], dim=1)
    return inputs


def _output(output):
    return {"logits": output.logits, "loss": output.loss}


def _token_loss(output, batch):
    return F.cross_entropy(output.logits.float().flatten(0, 1), batch["labels"].flatten(), reduction="sum")


def _count(batch):
    return batch["labels"].ne(-100).sum()


def _is_router(name, module):
    return name.endswith(".mlp.gate")


def _routing_scores(output):
    # The actual selection includes bias and group/block filtering. Raw logits alone cannot reproduce it.
    indices, _, logits = output
    return torch.zeros_like(logits).reshape(-1, logits.size(-1)).scatter_(1, indices.reshape(-1, 2), 1)


if __version__ == "5.17.0":
    for _key in ("llada21", "llada22"):
        _official = partial(_model, _key, reference=True)
        _spec = NumericsSpec(
            reference_fn=_official,
            blank_control_fn=_official,
            routers=Routers(_is_router, 2, _routing_scores),
            token_loss=TokenLoss(_token_loss, _count),
            use_model_loss=True,
        )
        model_zoo.register(
            f"transformers_{_key}_moe",
            partial(_model, _key),
            _batch,
            _output,
            itemgetter("loss"),
            model_attribute=ModelAttribute(has_control_flow=True, numerics=_spec),
        )
