"""Reuse PyTorch risk reductions and linear dot; fuse intervening feature arithmetic."""

import torch
import triton
import triton.language as tl


@triton.jit
def _features(
    RISK,
    R,
    A,
    OK,
    MEAN,
    STD,
    MU,
    SD,
    POSITION,
    OUT,
    N: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    CUR: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    LAYER: tl.constexpr,
    DEPTH: tl.constexpr,
    DYNAMIC: tl.constexpr,
    H0: tl.constexpr,
    H1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    action = i // 10
    row = action // 3
    head = row // T
    feat = i % 10
    r = tl.load(R + action, valid, 0)
    a = tl.load(A + action, valid, 0)
    r2 = tl.load(R + row * 3 + 2, valid, 0)
    a2 = tl.load(A + row * 3 + 2, valid, 0)
    ok = tl.load(OK + row * 3 + 2, valid, False)
    reader = ((r == r2) & (a == a2) & ok).to(tl.float32)
    current = (a >= P - CUR).to(tl.float32)
    start = RISK + head * S0 + row % T * S1
    high = tl.load(start + a, valid, 0)
    low = tl.load(start + r, valid, 0)
    scale = tl.load(STD + row, valid, 1.0)
    scale = tl.where(scale < 1.0e-6, 1.0e-6, scale)
    mean = tl.load(MEAN + row, valid, 0.0)
    gap = tl.div_rn(low - high, scale)
    response = tl.div_rn(high - mean, scale)
    if DYNAMIC:
        pos = tl.load(POSITION)
    else:
        pos = LAYER / DEPTH
    value = tl.where(feat == 0, 1.0, gap)
    for k in tl.static_range(8):
        fields = (
            response,
            reader,
            current,
            gap * reader,
            gap * current,
            pos,
            (head == H0).to(tl.float32),
            (head == H1).to(tl.float32),
        )
        value = tl.where(feat == k + 2, fields[k], value)
    mu = tl.load(MU + feat)
    sd = tl.load(SD + feat)
    tl.store(OUT + i, tl.div_rn(value - mu, sd), valid)


def normalized(risk, r, a, ok, layer, tiles, depth, special_heads, fraction, mu, sd):
    h, t, p = risk.shape
    f = torch.empty((h, t, 3, 10), device=r.device, dtype=torch.float32)
    mean = risk.mean(-1)
    std = risk.std(-1)
    _features[(triton.cdiv(f.numel(), 256),)](
        risk,
        r,
        a,
        ok,
        mean,
        std,
        mu,
        sd,
        mean if fraction is None else fraction,
        f,
        f.numel(),
        t,
        p,
        tiles,
        *risk.stride()[:2],
        layer,
        depth,
        fraction is not None,
        *special_heads,
        256,
        enable_fp_fusion=False,
    )
    return f
