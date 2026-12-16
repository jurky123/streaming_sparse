"""LongLive 5B cross-attention skip plus adaLN, preserving the BF16 round trip."""

import torch
import triton
import triton.language as tl


@triton.jit
def add_norm(X, A, S, T, Y, OUT, C, L, STR, eps, B: tl.constexpr):
    i = tl.program_id(0)
    d = tl.arange(0, B)
    j = i * C + d
    mod = i // L * STR + d
    valid = d < C
    x = tl.load(X + j, valid, 0.0).to(tl.float32)
    a = tl.load(A + j, valid, 0.0).to(tl.float32)
    v = (x + a).to(tl.bfloat16)
    tl.store(Y + j, v, valid)
    f = v.to(tl.float32)
    inv = 1.0 / C
    u = tl.where(valid, f - tl.sum(f, 0) * inv, 0.0)
    r = 1.0 / tl.sqrt(tl.sum(u * u, 0) * inv + eps)
    w = (u * r).to(tl.bfloat16).to(tl.float32)
    s = (
        (tl.load(S + mod, valid, 0.0).to(tl.float32) + 1.0)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    t = tl.load(T + mod, valid, 0.0).to(tl.float32)
    y = (w * s).to(tl.bfloat16).to(tl.float32) + t
    tl.store(OUT + j, y, valid)


def fused(x, a, s, t, eps, warps):
    y, o = torch.empty_like(x), torch.empty_like(x)
    add_norm[(7040,)](
        x, a, s, t, y, o, 3072, 880, s.stride(1), eps, 4096, num_warps=warps
    )
    return y, o
