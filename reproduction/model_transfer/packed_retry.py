"""Stable online softmax for SM80 tiles rejected by the fast first-page scale."""

import triton
import triton.language as tl


@triton.jit
def _update(logits, values, mx, den, accum):
    new_max = tl.maximum(mx, tl.max(logits, 1))
    weight = tl.exp2(logits - new_max[:, None])
    fade = tl.exp2(mx - new_max)
    hi = weight.to(tl.bfloat16)
    lo = (weight - hi.to(tl.float32)).to(tl.bfloat16)
    if values.dtype == tl.bfloat16:
        prod = tl.dot(hi, values) + tl.dot(lo, values)
    else:
        vh = values.to(tl.bfloat16)
        vl = (values - vh.to(tl.float32)).to(tl.bfloat16)
        prod = tl.dot(hi, vh) + tl.dot(lo, vh) + tl.dot(hi, vl) + tl.dot(lo, vl)
    return new_max, den * fade + tl.sum(weight, 1), accum * fade[:, None] + prod


@triton.jit
def retry(
    FLAGS,
    Q,
    K,
    V,
    IDS,
    MASK,
    START,
    LENGTH,
    LOGSIZE,
    KEY,
    MEAN,
    DETAIL,
    BASIS,
    OUT,
    H: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    if tl.load(FLAGS + head * T + tile):
        row = tile * 64 + tl.arange(0, 64)
        col = tl.arange(0, 64)
        d = tl.arange(0, 128)
        rank = tl.arange(0, 16)
        q = tl.load(Q + (row[:, None] * H + head) * 128 + d[None, :])
        mx = tl.full((64,), -1.0e30, tl.float32)
        den = tl.full((64,), 0.0, tl.float32)
        out = tl.full((64, 128), 0.0, tl.float32)
        for j in range(C):
            page = tl.load(IDS + (head * T + tile) * C + j)
            start = tl.load(START + page)
            length = tl.load(LENGTH + page)
            off = ((start + col) * H + head) * 128
            key = tl.load(K + off[None, :] + d[:, None], col[None, :] < length, 0)
            value = tl.load(V + off[:, None] + d[None, :], col[:, None] < length, 0)
            z = tl.where(
                col[None, :] < length,
                tl.dot(q, key) * 0.12751743082459868,
                -float("inf"),
            )
            mx, den, out = _update(z, value, mx, den, out)
        basis = tl.load(
            BASIS + (head * 128 + d[None, :]) * 8 + rank[:, None], rank[:, None] < 8, 0
        )
        for j in range(triton.cdiv(P, 16)):
            rep = 64 * j + col
            page = rep // 4
            skip = tl.load(MASK + (head * T + tile) * P + page, page < P, 1)
            key = tl.load(
                KEY + (head * P * 4 + rep[None, :]) * 128 + d[:, None],
                rep[None, :] < P * 4,
                0,
            )
            mean = tl.load(
                MEAN + (head * P + page[:, None]) * 128 + d[None, :],
                page[:, None] < P,
                0,
            ).to(tl.float32)
            code = tl.full((64, 16), 0.0, tl.float32)
            for hart in tl.static_range(3):
                raw = tl.load(
                    DETAIL
                    + ((head * P + page[:, None]) * 3 + hart) * 8
                    + rank[None, :],
                    (page[:, None] < P) & (rank[None, :] < 8),
                    0,
                ).to(tl.float32)
                phase = col % 4
                if hart == 0:
                    positive = phase < 2
                elif hart == 1:
                    positive = phase % 2 == 0
                else:
                    positive = (phase == 0) | (phase == 3)
                code += tl.where(positive[:, None], raw, -raw)
            value = mean + tl.dot(code, basis.to(tl.float32), input_precision="ieee")
            bias = tl.load(LOGSIZE + rep, rep < P * 4, -float("inf"))
            z = tl.dot(q, key) * 0.12751743082459868 + bias[None, :] + 4.0
            z = tl.where(~skip[None, :], z, -float("inf"))
            mx, den, out = _update(z, value, mx, den, out)
        tl.store(OUT + (row[:, None] * H + head) * 128 + d[None, :], out / den[:, None])
