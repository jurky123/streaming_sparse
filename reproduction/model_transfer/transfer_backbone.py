"""Shared SM80 inference kernels for the single-video transfer benchmark."""

from functools import lru_cache
import os
import struct
import sys

import torch

from hot_sm80 import launch
from local_experiments.video_runtime_v1.block_pointwise import fused as gated_residual


@lru_cache(None)
def _bits(eps):
    return struct.unpack("i", struct.pack("f", eps))[0]


def row_rms(x, norm):
    out = torch.empty_like(x)
    d = x.size(-1)
    launch("bb_rms", (x, norm.weight, out), x.numel() // d, d, _bits(norm.eps))
    return out


def _normalize(x, add, scale, shift, gate, eps, stage):
    n, d = x.shape[1:]
    residual = torch.empty_like(x) if stage else x
    out = torch.empty_like(x)
    launch(
        "bb_norm",
        (x, add, scale, shift, gate, residual, out),
        d,
        n,
        n // gate.size(1),
        gate.stride(1),
        _bits(eps),
        stage,
    )
    return residual, out


def _block(block, five):
    native = block.forward
    if five:
        from utils.adaln_triton import adaln_modulate_triton
        fuse_add = os.getenv("TRANSFER_ADD_NORM5") == "1"
        if fuse_add:
            from utils.adaln_triton import _adaln_modulate_kernel
            from transfer_adaln import fused as add_norm

    def forward(
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        **position,
    ):
        if (
            kv_cache is None
            or torch.is_grad_enabled()
            or x.size(0) != 1
            or x.dtype != torch.bfloat16
            or e.dtype != x.dtype
            or not x.is_contiguous()
        ):
            return native(
                x,
                e,
                seq_lens,
                grid_sizes,
                freqs,
                context,
                context_lens,
                block_mask,
                kv_cache,
                crossattn_cache,
                **position,
            )
        e = (block.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        # Preserve LongLive's native reduction and affine rounding.
        if five:
            frame = x.size(1) // e[0].size(1)
            q = adaln_modulate_triton(x, e[1], e[0], frame, eps=block.norm1.eps)
        else:
            _, q = _normalize(x, x, e[1], e[0], e[2], block.norm1.eps, 0)
        y = block.self_attn(q, seq_lens, grid_sizes, freqs, block_mask, kv_cache, **position)
        if five:
            y, update = y
        norm = block.norm3
        x, normalized = _normalize(x, y, norm.weight, norm.bias, e[2], norm.eps, 2)
        cross = block.cross_attn(normalized, context, context_lens, crossattn_cache=crossattn_cache)
        if five and fuse_add and x.shape == (1, 7040, 3072) and frame == 880:
            # norm1 already tuned this exact shape. Reuse its reduction tree.
            warps = _adaln_modulate_kernel.best_config.num_warps
            x, q = add_norm(x, cross, e[4], e[3], block.norm2.eps, warps)
        elif five:
            x = x + cross
            q = adaln_modulate_triton(x, e[4], e[3], frame, eps=block.norm2.eps)
        else:
            x, q = _normalize(x, cross, e[4], e[3], e[5], block.norm2.eps, 1)
        x = gated_residual(x, block.ffn(q), e[5], None, False)
        return (x, update) if five else x

    return forward


def _angles(freqs):
    """The single-shot 32-frame grid with relative times starting at zero."""
    temporal, height, width = freqs.split([22, 21, 21], 1)
    grid = torch.cat(
        [
            temporal[:32, None, None].expand(32, 22, 40, -1),
            height[None, :22, None].expand(32, 22, 40, -1),
            width[None, None, :40].expand(32, 22, 40, -1),
        ],
        -1,
    ).reshape(-1, 64)
    return grid.real.float().contiguous(), grid.imag.float().contiguous()


def _rotate5(x, cos, sin):
    y = torch.empty_like(x)
    launch("bb_rope5", (x, cos, sin, y), x.size(0))
    return y


def _rotated5(attn, x, cache, end, current_end, angles):
    # LongLive rewrites the last eight frames at every denoising step.
    # Every earlier frame keeps the same relative position until the next roll.
    keys, values = cache["k"], cache["v"]
    rolling = end > keys.size(1)
    end = min(end, keys.size(1))
    start = end - 7040
    cos, sin = angles
    if "rotated_k" not in cache:
        cache["rotated_k"] = torch.empty_like(keys)
    rotated = cache["rotated_k"]
    q = x.new_empty((1, 7040, 24, 128))
    launch("bb_rms_rope5", (attn.q(x), attn.norm_q.weight, cos[start:], sin[start:], q, q),
           _bits(attn.norm_q.eps), 0)
    if rolling:
        k = attn.norm_k(attn.k(x))
        launch("bb_roll5", (keys, values, k, attn.v(x)))
        launch("bb_rope5", (keys, cos, sin, rotated), end)
    else:
        if start and cache.get("rotated_end") not in (current_end, current_end - 7040):
            launch("bb_rope5", (keys, cos, sin, rotated), start)
        launch("bb_rms_rope5", (attn.k(x), attn.norm_k.weight, cos[start:], sin[start:],
                                rotated[:, start:end], keys[:, start:end]), _bits(attn.norm_k.eps), 1)
        dest = values[:, start:end].view(1, 7040, 3072)
        if getattr(attn.v, "transfer_linear", False):
            attn.v(x, out=dest)
        else:
            torch.addmm(attn.v.bias, x[0], attn.v.weight.t(), out=dest[0])
    cache["rotated_end"] = current_end
    return q, rotated[:, :end], values[:, :end], end


def _longlive(attn, module, angles, rotated=False):
    native = attn.forward

    def forward(
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        t_scale=1.0,
        use_relative_rope=False,
        method="linear",
        original_seq_len=None,
        temporal_offset=0.0,
    ):
        meta = module._CURRENT_GRID_META
        if not (
            kv_cache is not None
            and use_relative_rope
            and t_scale == 1.0
            and not torch.is_grad_enabled()
            and x.dtype == torch.bfloat16
            and x.shape == (1, 7040, 3072)
            and attn.sink_size == 1
            and not kv_cache.get("quantized")
            and not meta.get("pinned_len")
            and kv_cache["k"].size(1) == 28160
            and meta.get("h") == 22
            and meta.get("w") == 40
        ):
            if rotated and kv_cache is not None:
                kv_cache.pop("rotated_end", None)
            return native(
                x,
                seq_lens,
                grid_sizes,
                freqs,
                block_mask,
                kv_cache,
                current_start,
                cache_start,
                t_scale,
                use_relative_rope,
                method,
                original_seq_len,
                temporal_offset,
            )
        # Relative RoPE in the upstream cache path uses the local window
        # index, independent of current_start and any absolute shot offset.
        if rotated:
            if not angles:
                angles.extend(_angles(freqs))
            current_end = current_start + 7040
            end = meta["local_end_index"] + current_end - meta["global_end_index"]
            q, keys, values, end = _rotated5(attn, x, kv_cache, end, current_end, angles)
            y = module.attention(q, keys, values)
            return attn.o(y.flatten(2)), (current_end, end, None)
        q = attn.norm_q(attn.q(x)).view(7040, 24, 128)
        k = attn.norm_k(attn.k(x)).view(1, 7040, 24, 128)
        v = attn.v(x).view_as(k)
        keys, values = kv_cache["k"], kv_cache["v"]
        current_end = current_start + 7040
        end = meta["local_end_index"] + current_end - meta["global_end_index"]
        if end > 28160:
            launch("bb_roll5", (keys, values, k, v))
            end = 28160
        else:
            keys[:, end - 7040 : end].copy_(k)
            values[:, end - 7040 : end].copy_(v)
        if not angles:
            angles.extend(_angles(freqs))
        cos, sin = angles
        keys = _rotate5(keys[0, :end], cos, sin)
        q = _rotate5(q, cos[end - 7040 : end], sin[end - 7040 : end])
        y = module.attention(q[None], keys[None], values[:, :end])
        # Inference owns one cache per layer. The upstream model still
        # publishes both counters at the end of the step.
        return attn.o(y.flatten(2)), (current_end, end, None)

    return forward


def _causvid(attn, module):
    native = attn.forward

    def forward(
        x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, kv_start=0, kv_end=0, rope_start=0
    ):
        if (
            kv_cache is None
            or torch.is_grad_enabled()
            or x.dtype != torch.bfloat16
            or x.shape != (1, 4680, 5120)
            or not x.is_contiguous()
            or freqs.dtype != torch.complex128
            or not freqs.is_contiguous()
        ):
            return native(
                x, seq_lens, grid_sizes, freqs, block_mask, kv_cache, kv_start, kv_end, rope_start
            )
        _, h, w = grid_sizes[0].tolist()
        start = rope_start // (h * w)
        keys, values = kv_cache["k"], kv_cache["v"]
        q = x.new_empty((1, 4680, 40, 128))
        for src, norm, out in ((attn.q, attn.norm_q, q), (attn.k, attn.norm_k, keys[:, kv_start:kv_end])):
            launch("bb_rope14", (src(x), norm.weight, out, freqs), 4680, h, w, start, _bits(norm.eps))
        dest = values[:, kv_start:kv_end].view(1, 4680, 5120)
        if getattr(attn.v, "transfer_linear", False):
            attn.v(x, out=dest)
        else:
            torch.addmm(attn.v.bias, x[0], attn.v.weight.t(), out=dest[0])
        y = module.attention(q, keys[:, :kv_end], values[:, :kv_end])
        return attn.o(y.flatten(2))

    return forward


def _text_cache(attn, module):
    """LongLive resets is_init before the first step of every prompt block."""
    native = attn.forward

    def forward(x, context, context_lens, is_teacher_forcing=False, crossattn_cache=None):
        if is_teacher_forcing or crossattn_cache is None or x.size(0) != 1 or context.size(0) != 1:
            return native(x, context, context_lens, is_teacher_forcing, crossattn_cache)
        q = attn.norm_q(attn.q(x)).view(1, -1, 24, 128)
        if not crossattn_cache["is_init"]:
            crossattn_cache["k"] = attn.norm_k(attn.k(context)).view(1, -1, 24, 128)
            crossattn_cache["v"] = attn.v(context).view(1, -1, 24, 128)
            crossattn_cache["is_init"] = True
        y = module.flash_attention(q, crossattn_cache["k"], crossattn_cache["v"], k_lens=context_lens)
        return attn.o(y.flatten(2))

    return forward


def install(generator, five):
    blocks = generator.model.blocks
    module = sys.modules[type(blocks[0].self_attn).__module__]
    angles = []
    square_only = os.getenv("TRANSFER_SQUARE") == "1"
    for b in blocks:
        if five and os.getenv("TRANSFER_PANEL5") == "1":
            from transfer_linear import install_panel5

            install_panel5(b)
        elif square_only or os.getenv("TRANSFER_LINEAR") == "1":
            from transfer_linear import install as install_linear

            install_linear(b, five, square_only=square_only)
        if (
            os.getenv("TRANSFER_BLOCK_NORM") == "1"
            and isinstance(b.norm3, torch.nn.LayerNorm)
            and (not five or module._TRITON_ADALN_ENABLED)
        ):
            b.forward = _block(b, five)
        if five and os.getenv("TRANSFER_TEXT_KV5") == "1":
            b.cross_attn.forward = _text_cache(b.cross_attn, module)
        a = b.self_attn
        if five and os.getenv("TRANSFER_STREAM_KV5") == "1" and module._TRITON_ROPE_ENABLED:
            a.forward = _longlive(a, module, angles, os.getenv("TRANSFER_ROTATED_K5") == "1")
        if not five and os.getenv("TRANSFER_DIRECT_QKV14") == "1":
            a.forward = _causvid(a, module)
