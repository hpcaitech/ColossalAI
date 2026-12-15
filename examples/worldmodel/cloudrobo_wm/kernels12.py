"""Opt-in 1.2 operator experiments; count actual calls, never claim full parity."""

import types

import torch


def install_npu_fp32_rope(model, device, *, max_cached_freqs=16):
    """Experimental FP32 interleaved RoPE; cache frequencies only within a microbatch."""
    from collections import OrderedDict

    import cloudrobo_wm.posttrain.models.mot as mot_module
    import cloudrobo_wm.posttrain.models.wan_video_dit as wan_module

    if max_cached_freqs < 1:
        raise ValueError("max_cached_freqs must be positive")
    modules = (mot_module, wan_module)
    originals = [module.rope_apply for module in modules]
    original_build = model.mot._build_expert_attention_io
    cache = OrderedDict()
    counts = {"calls": 0, "qk_batched": 0}
    state = dict(modules=modules, originals=originals, clear_cache=cache.clear, enabled=True)

    def frequencies(freqs, s, half, device):
        key = (
            freqs.data_ptr(),
            freqs.storage_offset(),
            tuple(freqs.shape),
            tuple(freqs.stride()),
            freqs._version,
            freqs.device,
            device,
        )
        entry = cache.get(key)
        if entry is None:
            f = freqs.to(device=device, dtype=torch.float32).reshape(s, -1, half, 2)
            if f.shape[1] != 1:
                raise ValueError("Unexpected frequency head dimension")
            cos = f[..., 0].unsqueeze(0).repeat_interleave(2, -1).contiguous()
            sin = f[..., 1].unsqueeze(0).repeat_interleave(2, -1).contiguous()
            entry = (freqs, cos, sin)
            cache[key] = entry
            while len(cache) > max_cached_freqs:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return entry[1:]

    def rope(value, freqs, num_heads):
        if value.device.type != "npu" or freqs.is_complex():
            return originals[0](value, freqs, num_heads)
        import torch_npu

        b, s, width = value.shape
        head_dim = width // num_heads
        cos, sin = frequencies(freqs, s, head_dim // 2, value.device)
        result = torch_npu.npu_rotary_mul(
            value.reshape(b, s, num_heads, head_dim).float(), cos, sin, rotary_mode="interleave"
        )
        counts["calls"] += 1
        return result.reshape(b, s, width).to(value.dtype)

    def apply_qk(q, k, freqs, num_heads):
        if q.device.type != "npu" or freqs.is_complex() or q.shape != k.shape or q.dtype != k.dtype:
            return rope(q, freqs, num_heads), rope(k, freqs, num_heads)
        import torch_npu

        b, s, width = q.shape
        head_dim = width // num_heads
        cos, sin = frequencies(freqs, s, head_dim // 2, q.device)
        qk = torch.cat((q, k), dim=0).reshape(2 * b, s, num_heads, head_dim).float()
        result = torch_npu.npu_rotary_mul(qk, cos, sin, rotary_mode="interleave").reshape(2 * b, s, width).to(q.dtype)
        counts["calls"] += 2
        counts["qk_batched"] += 1
        return result[:b], result[b:]

    def build(self, expert, block, x, freqs, t_mod):
        if not state["enabled"]:
            return original_build(expert, block, x, freqs, t_mod)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        from cloudrobo_wm.posttrain.models.wan_video_dit import modulate

        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)
        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        q, k = apply_qk(q, k, freqs, block.num_heads)
        ckpt = bool(getattr(expert, "use_gradient_checkpointing", False))
        return q, k, v, x, gate_msa, shift_mlp, scale_mlp, gate_mlp, ckpt

    for module in modules:
        module.rope_apply = rope
    model.mot._build_expert_attention_io = types.MethodType(build, model.mot)
    state.update(accelerated=rope, apply_qk=apply_qk, original_build=original_build)
    model._kernel12_rope = state
    return counts


def install_bsh_flash_attention(model, policy):
    import cloudrobo_wm.posttrain.models.mot as mot_module
    import cloudrobo_wm.posttrain.models.wan_video_dit as wan_module

    modules = (mot_module, wan_module)
    originals = [module.flash_attention for module in modules]
    counts = {"calls": 0}

    def flash(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
        if compatibility_mode and policy.fast_bsh:
            result = policy.bsh_attention(q, k, v, num_heads, ctx_mask)
            if result is not None:
                counts["calls"] += 1
                return result
        return originals[0](q, k, v, num_heads, ctx_mask=ctx_mask, compatibility_mode=compatibility_mode)

    for module in modules:
        module.flash_attention = flash
    model._kernel12_flash_attn = dict(modules=modules, originals=originals, accelerated=flash)
    return counts


def install_npu_gelu(model):
    counts = {"patched_modules": 0, "calls": 0}
    for module in model.modules():
        if not isinstance(module, torch.nn.GELU) or module.approximate != "tanh":
            continue
        original = module.forward

        def forward(self, value):
            if value.device.type != "npu":
                return self._kernel12_gelu_orig(value)
            import torch_npu

            counts["calls"] += 1
            return torch_npu.npu_gelu(value, approximate="tanh")

        module._kernel12_gelu_orig = original
        module._kernel12_gelu_accel = types.MethodType(forward, module)
        module.forward = module._kernel12_gelu_accel
        counts["patched_modules"] += 1
    if not counts["patched_modules"]:
        raise RuntimeError("No tanh GELU modules found")
    return counts
