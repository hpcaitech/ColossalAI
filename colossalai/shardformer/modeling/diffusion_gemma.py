"""Selected-canvas, text-only DiffusionGemma training preparation.

The objective is injected; shared categorical objectives live in colossalai.nn.
All random draws (corruption, selected canvas, self-conditioning) are inputs,
not side effects of forward. This is not the full JAX SFT data pipeline.
"""

from collections import defaultdict
from typing import Callable, Dict, Tuple

import torch
from torch import Tensor, nn


def parameter_aliases(model: nn.Module) -> Tuple[Tuple[str, ...], ...]:
    """Describe actual shared Parameters, without counting buffers or copies."""
    groups = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups[id(parameter)].append(name)
    return tuple(sorted(tuple(names) for names in groups.values() if len(names) > 1))


def freeze_non_text(backbone: nn.Module) -> None:
    """Keep the native vision modules loadable but outside text training."""
    backbone.model.encoder.vision_tower.requires_grad_(False)
    backbone.model.encoder.embed_vision.requires_grad_(False)


class DiffusionGemmaTrainingModel(nn.Module):
    """Run clean encoding, detached self-conditioning, then a trainable decode.

    ``objective(logits, labels, valid_mask)`` must return one loss per example,
    preserving the official per-example normalization. Noise and supervision
    masks are independent: uncorrupted target tokens are also supervised.

    A full DynamicCache retains the clean encoder graph, including positions
    before a selected canvas in long examples. Explicit masks hide current and
    future clean targets from the decoder. This correctness path uses a dense
    cache and masks; it is not a long-sequence memory optimization.
    """

    def __init__(self, backbone: nn.Module, objective: Callable[[Tensor, Tensor, Tensor], Tensor]):
        super().__init__()
        if not callable(objective):
            raise TypeError("A shared per-example objective callback is required")
        for module in (backbone.model.encoder.vision_tower, backbone.model.encoder.embed_vision):
            if any(p.requires_grad for p in module.parameters()):
                raise ValueError("Freeze non-text parameters explicitly before text-only training")
        if not backbone.config.tie_word_embeddings:
            raise ValueError("DiffusionGemma training requires native encoder/decoder weight ties")
        self.backbone = backbone
        self.objective = objective

    @property
    def config(self):
        return self.backbone.config

    def gradient_checkpointing_enable(self, **kwargs):
        self.backbone.gradient_checkpointing_enable(**kwargs)

    def _logits(self, hidden_states: Tensor) -> Tensor:
        # Match HF's FP32 logits and softcap, including with a float64 backbone.
        logits = self.backbone.lm_head(hidden_states).float()
        cap = self.backbone.final_logit_softcapping
        return torch.tanh(logits / cap) * cap

    def forward(
        self,
        clean_input_ids: Tensor,
        valid_mask: Tensor,
        prefix_lengths: Tensor,
        noisy_canvas_ids: Tensor,
        canvas_labels: Tensor,
        canvas_mask: Tensor,
        encoder_labels: Tensor,
        encoder_target_mask: Tensor,
        self_conditioning: Tensor,
    ) -> Dict[str, Tensor]:
        from transformers import DynamicCache

        self._validate(
            clean_input_ids,
            valid_mask,
            prefix_lengths,
            noisy_canvas_ids,
            canvas_labels,
            canvas_mask,
            encoder_labels,
            encoder_target_mask,
            self_conditioning,
        )
        batch, length = clean_input_ids.shape
        canvas_length = noisy_canvas_ids.shape[1]
        positions = torch.arange(length, device=clean_input_ids.device)
        causal = positions[:, None] >= positions[None, :]
        allowed_encoder = valid_mask[:, :, None] & valid_mask[:, None, :] & causal[None]
        # An invalid query may have no valid key in its sliding window. HF's
        # FP32 softmax would turn a fully masked FP64 row into NaNs, including
        # gradients even when that row has zero loss weight. Isolate padding
        # queries on their own diagonal; valid queries still cannot see them.
        diagonal = torch.eye(length, device=clean_input_ids.device, dtype=torch.bool)
        allowed_encoder = allowed_encoder | (~valid_mask[:, :, None] & diagonal[None])
        encoder_masks = {}
        for kind in set(self.config.text_config.layer_types):
            allowed_layer = allowed_encoder
            if kind == "sliding_attention":
                window = self.config.text_config.sliding_window
                allowed_layer = allowed_layer & ((positions[:, None] - positions[None, :]) < window)[None]
            encoder_masks[kind] = torch.zeros(
                (batch, 1, length, length),
                device=clean_input_ids.device,
                dtype=self.backbone.model.encoder.get_input_embeddings().weight.dtype,
            ).masked_fill(~allowed_layer[:, None], float("-inf"))
        # Do not use DynamicCache(config=...): sliding caches evict the history
        # needed when a per-example selected canvas precedes the sequence end.
        encoded = self.backbone.model.encoder(
            input_ids=clean_input_ids,
            attention_mask=encoder_masks,
            position_ids=positions[None].expand(batch, -1),
            past_key_values=DynamicCache(),
        )
        prefix_mask = valid_mask & (positions[None] < prefix_lengths[:, None])
        allowed = torch.cat((prefix_mask, canvas_mask), dim=-1)
        bias = torch.zeros(
            (batch, 1, canvas_length, length + canvas_length),
            device=clean_input_ids.device,
            dtype=encoded.last_hidden_state.dtype,
        ).masked_fill(~allowed[:, None, None, :], float("-inf"))
        kwargs = dict(
            decoder_input_ids=noisy_canvas_ids,
            past_key_values=encoded.past_key_values,
            decoder_position_ids=prefix_lengths[:, None]
            + torch.arange(canvas_length, device=clean_input_ids.device)[None],
            decoder_attention_mask={kind: bias for kind in set(self.config.text_config.layer_types)},
        )
        with torch.no_grad():
            first = self._logits(self.backbone.model.decoder(**kwargs).last_hidden_state)
        # Google's SFT reference uses zero logits when self-conditioning is off.
        # HF self_conditioning_mask=False instead zeros the soft embedding.
        conditioning = torch.where(self_conditioning[:, None, None], first.detach(), torch.zeros_like(first))
        decoded = self.backbone.model.decoder(**kwargs, self_conditioning_logits=conditioning)
        logits = self._logits(decoded.last_hidden_state)
        encoder_logits = self._logits(encoded.last_hidden_state)
        decoder_loss = self.objective(logits, canvas_labels, canvas_mask)
        encoder_loss = self.objective(encoder_logits, encoder_labels, encoder_target_mask)
        if decoder_loss.shape != (batch,) or encoder_loss.shape != (batch,):
            raise ValueError("The objective must return one scalar per example for each loss")
        return dict(
            loss=(decoder_loss + encoder_loss).mean(),
            logits=logits,
            encoder_logits=encoder_logits,
            decoder_loss=decoder_loss,
            encoder_loss=encoder_loss,
            first_pass_logits=first,
            encoder_valid_mask=valid_mask,
            canvas_valid_mask=canvas_mask,
        )

    def _validate(self, clean, valid, prefix, noisy, labels, mask, enc_labels, enc_mask, sc):
        if clean.ndim != 2 or clean.dtype != torch.long or 0 in clean.shape:
            raise ValueError("clean_input_ids must be nonempty (batch, length) int64")
        batch, length = clean.shape
        if noisy.ndim != 2 or noisy.dtype != torch.long or noisy.shape[0] != batch or noisy.shape[1] == 0:
            raise ValueError("noisy_canvas_ids must be nonempty (batch, canvas_length) int64")
        if prefix.shape != (batch,) or prefix.dtype != torch.long or ((prefix < 1) | (prefix >= length)).any():
            raise ValueError("prefix_lengths must select a nonempty clean prefix and leave a target")
        if labels.shape != noisy.shape or enc_labels.shape != clean.shape:
            raise ValueError("Canvas/encoder labels must match their logits sequence shapes")
        if labels.dtype != torch.long or enc_labels.dtype != torch.long:
            raise ValueError("Labels must be int64; supervision is selected by explicit masks")
        for tensor, shape in ((valid, clean.shape), (mask, noisy.shape), (enc_mask, clean.shape), (sc, (batch,))):
            if tensor.shape != shape or tensor.dtype != torch.bool:
                raise ValueError("valid, target and self-conditioning masks must be boolean with matching shapes")
        if any(t.device != clean.device for t in (valid, prefix, noisy, labels, mask, enc_labels, enc_mask, sc)):
            raise ValueError("All training inputs must share a device")
        vocab = self.config.text_config.vocab_size
        if any(((ids < 0) | (ids >= vocab)).any() for ids in (clean, noisy, labels, enc_labels)):
            raise ValueError("Token IDs must be within the vocabulary, including unsupervised positions")
        if (clean == self.config.image_token_id).any():
            raise ValueError("Image placeholders are not valid text-only encoder inputs")
        positions = torch.arange(length, device=clean.device)
        if not (valid & (positions[None] < prefix[:, None])).any(dim=1).all():
            raise ValueError("Each example needs a valid prefix key to avoid fully masked attention rows")
        if (enc_mask & ~valid).any():
            raise ValueError("Encoder supervision cannot include padding")
        canvas_positions = prefix[:, None] + torch.arange(noisy.shape[1], device=clean.device)[None]
        in_bounds = canvas_positions < length
        canvas_valid = valid.gather(1, canvas_positions.clamp(max=length - 1)) & in_bounds
        if (mask & ~canvas_valid).any():
            raise ValueError("Canvas supervision cannot include padding or out-of-range clean positions")


def replace_diffusion_gemma_experts(model):
    """Reuse the merged Gemma adapter, keeping every encoder/decoder weight alias.

    This is replicated DP (EP=1). Replace modules without cloning Parameters,
    including when the original expert module itself is aliased.
    """
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaTextExperts

    from .gemma4 import Gemma4GroupedExperts

    replacements = {}
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, DiffusionGemmaTextExperts):
                key = id(child)
                if key not in replacements:
                    replacements[key] = Gemma4GroupedExperts.from_native_module(child)
                setattr(parent, name, replacements[key])
    return model
