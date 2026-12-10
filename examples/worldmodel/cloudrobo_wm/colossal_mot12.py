"""Experimental CloudRobo 1.2 adapter using ColossalAI's MoTLayerDriver.

Keep official expert modules/weights and input preparation. The driver performs
layer scheduling and handles native, dual-action, auxiliary and history streams.
"""

import json
import types
from pathlib import Path

import torch

from colossalai.multimodal.mot import LayerCouplingMode, LayerCouplingSchedule, MoTLayerDriver, MoTStreamSpec


def install_colossal_mot(mot, *, profile=None, shape_log=None, checkpoint_layer_mask=None):
    shape_pending = shape_log is not None

    def forward(
        self,
        embeds_all,
        attention_mask,
        freqs_all,
        context_all,
        t_mod_all,
        sub_stream_lens=None,
        sub_stream_self_masks=None,
        auxiliary_length=0,
    ):
        nonlocal shape_pending
        from cloudrobo_wm.posttrain.history.mot import batch_mask
        from cloudrobo_wm.posttrain.models.dual_cooperative_action import (
            _contexts,
            _split_hbridge,
            _visual_cannot_read_action,
        )

        video, action = embeds_all["video"], embeds_all["action"]
        dual = "action_eef" in self.mixtures
        horizon = action.shape[1] // (2 if dual else 1)
        if dual and action.shape[1] != 2 * horizon:
            raise ValueError("Packed dual action length is invalid")
        if dual:
            lens, masks = _split_hbridge(sub_stream_lens, sub_stream_self_masks, horizon)
            attention_mask = _visual_cannot_read_action(attention_mask, video.shape[1])
            xs = (video, *action.chunk(2, 1))
            freqs = (freqs_all["video"], *freqs_all["action"].chunk(2, 0))
            mods = (t_mod_all["video"], *t_mod_all["action"])
            contexts = (context_all["video"], *_contexts(context_all["action"]))
        else:
            lens, masks = sub_stream_lens, sub_stream_self_masks
            xs = (video, action)
            freqs = (freqs_all["video"], freqs_all["action"])
            mods = (t_mod_all["video"], t_mod_all["action"])
            contexts = (context_all["video"], context_all["action"])
        names = tuple(self.expert_order)
        lengths = tuple(x.shape[1] for x in xs)
        if len(names) != len(xs) or lens is None or masks is None or sum(lens) != sum(lengths):
            raise ValueError("Unexpected CloudRobo expert or HBridge layout")
        batch = len(video)
        masks = [batch_mask(mask, batch) for mask in masks]
        attention_mask = batch_mask(attention_mask, batch)
        payload = self._payload(batch, lens, auxiliary_length) if hasattr(self, "history_conditioning") else None
        streams = [MoTStreamSpec(name, self.mixtures[name]) for name in names]
        states = dict(zip(names, xs))
        frequency = dict(zip(names, freqs))
        modulation = dict(zip(names, mods))
        context = dict(zip(names, contexts))
        if payload is not None:
            streams.append(MoTStreamSpec("history", self.mixtures[names[0]]))
            states["history"] = payload["tokens"]
            frequency["history"] = payload["freqs"]
            modulation["history"] = payload["t_mod"]
        history_ctx = None
        if payload is not None:
            hmask = payload["query_valid"][:, :, None] & payload["valid"][:, None, :]
            hmask_outer0 = hmask[:, : lens[0]]
            hadd_mask_inner = torch.cat((hmask, ~hmask.any(-1, keepdim=True)), -1)
            hadd_mask_outer0 = torch.cat((hmask_outer0, ~hmask_outer0.any(-1, keepdim=True)), -1)
            hself_mask = torch.cat(
                (payload["self_mask"], payload["valid"][:, :, None] & payload["current_valid"][:, None, :]), -1
            )
            history_ctx = context[names[0]]
            if isinstance(history_ctx, dict):
                history_ctx_mask = history_ctx["mask"]
                if history_ctx_mask is not None and history_ctx_mask.ndim == 3:
                    history_ctx_mask = history_ctx_mask[:, :1].expand(-1, states["history"].shape[1], -1)
                history_ctx = dict(context=history_ctx["context"], mask=history_ctx_mask)

        def normalize_context_mask(value):
            if isinstance(value, dict) and value.get("mask") is not None and value["mask"].ndim == 3:
                return dict(value, mask=value["mask"].unsqueeze(1))
            return value

        context = {name: normalize_context_mask(value) for name, value in context.items()}
        history_ctx = normalize_context_mask(history_ctx)
        aux_mask = (
            attention_mask[:, lengths[0] - auxiliary_length : lengths[0], : lengths[0]] if auxiliary_length else None
        )
        modes = tuple(
            LayerCouplingMode.SPLIT if self.hbridge_enabled and self._is_outer_layer(i) else LayerCouplingMode.JOINT
            for i in range(self.num_layers)
        )
        shape_entries = {} if shape_pending else None

        def instrument_attention(tag):
            original = self._mixed_attention

            def measured(query, key, value, attention_mask=None):
                if shape_entries is not None:
                    mask_shape = tuple(attention_mask.shape) if attention_mask is not None else None
                    entry_key = (tag, tuple(query.shape), tuple(key.shape), mask_shape)
                    if attention_mask is None:
                        all_true, empty, fraction = True, False, 1.0
                    else:
                        mask = attention_mask.detach().bool()
                        all_true = bool(mask.all().item())
                        empty = bool((~mask.any(dim=-1)).any().item())
                        fraction = float(mask.float().mean().item())
                    entry = shape_entries.get(entry_key)
                    if entry is None:
                        entry = dict(
                            tag=tag,
                            q_shape=list(query.shape),
                            k_shape=list(key.shape),
                            mask_shape=list(mask_shape) if mask_shape is not None else None,
                            mask_is_none=attention_mask is None,
                            all_true=all_true,
                            any_empty_row=empty,
                            true_frac=fraction,
                            calls=0,
                        )
                        shape_entries[entry_key] = entry
                    else:
                        entry["all_true"] = entry["all_true"] and all_true
                        entry["any_empty_row"] = entry["any_empty_row"] or empty
                        entry["true_frac"] = (entry["true_frac"] * entry["calls"] + fraction) / (entry["calls"] + 1)
                    entry["calls"] += 1
                if profile is None:
                    return original(query, key, value, attention_mask=attention_mask)
                with profile.section(tag):
                    return original(query, key, value, attention_mask=attention_mask)

            return measured

        if profile is not None or shape_entries is not None:
            native_attention = instrument_attention("mot_attn_native")
            history_add_attention = instrument_attention("mot_attn_hist_add")
            history_self_attention = instrument_attention("mot_attn_hist_self")
        else:
            native_attention = history_add_attention = history_self_attention = self._mixed_attention

        def pre(spec, index, tokens, unused):
            block = spec.expert.blocks[index]
            q, k, v, *rest = self._build_expert_attention_io(
                spec.expert, block, tokens, frequency[spec.name], modulation[spec.name]
            )
            shape = (self.num_heads, self.attn_head_dim)
            return q.unflatten(-1, shape), k.unflatten(-1, shape), v.unflatten(-1, shape), (block, rest)

        def post(spec, index, attention, residual, unused):
            block, (x, gate, shift, scale, mlp_gate, ckpt) = residual
            if spec.name == "history" and index == self.num_layers - 1:
                return x
            ctx = context.get(spec.name)
            if spec.name == "history":
                ctx = history_ctx
            updated = self._apply_post_with_optional_checkpoint(
                block, x, gate, shift, scale, mlp_gate, ckpt, attention.flatten(-2), ctx
            )
            return torch.where(payload["valid"][..., None], updated, 0) if spec.name == "history" else updated

        if profile is not None:
            pre_unprofiled, post_unprofiled = pre, post

            def pre(spec, index, tokens, unused):
                with profile.section("mot_pre"):
                    return pre_unprofiled(spec, index, tokens, unused)

            def post(spec, index, attention, residual, unused):
                with profile.section("mot_post"):
                    return post_unprofiled(spec, index, attention, residual, unused)

        class CloudRoboDriver(MoTLayerDriver):
            def _run_attention(driver, layer_idx, qs, ks, vs, **unused):
                native_count = len(names)
                q, k, v = (torch.cat(items[:native_count], dim=1).flatten(-2) for items in (qs, ks, vs))
                outer = driver.schedule.mode_at(layer_idx) is LayerCouplingMode.SPLIT
                if payload is not None:
                    hq = qs[-1].flatten(-2)
                    hk = torch.where(payload["valid"][..., None], ks[-1].flatten(-2), 0)
                    hv = torch.where(payload["valid"][..., None], vs[-1].flatten(-2), 0)
                    gate = torch.cat(
                        [self.history_conditioning.gates[layer_idx, i].expand(n) for i, n in enumerate(lengths)]
                    )[None, :, None]

                def add_history(query, key, value, mask, hmask, hgate):
                    old = native_attention(query, key, value, attention_mask=mask)
                    result = history_add_attention(
                        query,
                        torch.cat((hk, torch.zeros_like(hk[:, :1])), 1),
                        torch.cat((hv, torch.zeros_like(hv[:, :1])), 1),
                        attention_mask=hmask,
                    )
                    return old + torch.tanh(hgate).to(result.dtype) * result

                if outer:
                    pieces, start = [], 0
                    for length, mask in zip(lens, masks):
                        sl = slice(start, start + length)
                        if auxiliary_length and start == lengths[0] - auxiliary_length:
                            end = lengths[0]
                            value = native_attention(q[:, sl], k[:, :end], v[:, :end], attention_mask=aux_mask)
                        elif start == 0 and payload is not None:
                            value = add_history(q[:, sl], k[:, sl], v[:, sl], mask, hadd_mask_outer0, gate[:, sl])
                        else:
                            value = native_attention(q[:, sl], k[:, sl], v[:, sl], attention_mask=mask)
                        pieces.append(value)
                        start += length
                    mixed = torch.cat(pieces, 1)
                elif payload is None:
                    mixed = native_attention(q, k, v, attention_mask=attention_mask)
                else:
                    mixed = add_history(q, k, v, attention_mask, hadd_mask_inner, gate)
                outputs = [part.unflatten(-1, (self.num_heads, self.attn_head_dim)) for part in mixed.split(lengths, 1)]
                if payload is not None:
                    if layer_idx < self.num_layers - 1:
                        hm = history_self_attention(
                            hq, torch.cat((hk, k), 1), torch.cat((hv, v), 1), attention_mask=hself_mask
                        )
                    else:
                        hm = torch.zeros_like(hq)
                    outputs.append(hm.unflatten(-1, (self.num_heads, self.attn_head_dim)))
                return outputs

        driver = CloudRoboDriver(
            streams,
            LayerCouplingSchedule(modes),
            pre_attn_fn=pre,
            post_attn_fn=post,
            checkpoint_layers=self.checkpoint_full_layers,
            checkpoint_layer_mask=getattr(self, "_colossal_mot_ckpt_mask", checkpoint_layer_mask),
        )
        result = driver.run(states, training=self.training)
        if shape_entries is not None:
            context_lengths = {}
            for name, value in context.items():
                tensor = value.get("context") if isinstance(value, dict) else value
                context_lengths[name] = int(tensor.shape[-2]) if torch.is_tensor(tensor) and tensor.ndim >= 2 else None
            report = dict(
                num_layers=self.num_layers,
                num_heads=self.num_heads,
                attn_head_dim=self.attn_head_dim,
                expert_order=list(names),
                hbridge_enabled=self.hbridge_enabled,
                checkpoint_full_layers=self.checkpoint_full_layers,
                stream_lengths={name: int(value.shape[1]) for name, value in states.items()},
                context_lengths=context_lengths,
                attention=list(shape_entries.values()),
            )
            path = Path(shape_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            shape_pending = False
            shape_entries = None
        return dict(
            video=result[names[0]], action=torch.cat([result[n] for n in names[1:]], 1) if dual else result[names[1]]
        )

    mot.forward = types.MethodType(forward, mot)
