"""Compute both disjoint swap pools from the same Reader states and exact-set mass."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from local_experiments.video_runtime_v1 import reader_reduce


@triton.jit
def _gains(
    CAND,
    H,
    ERROR,
    LOGZ,
    OUT,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    A: tl.constexpr,
    R0: tl.constexpr,
    A0: tl.constexpr,
):
    b = tl.program_id(0)
    action = tl.program_id(1)
    m = tl.arange(0, M)
    d = tl.arange(0, 16)
    offset = (b * M + m) * K * 34
    left = CAND + offset + (R0 + action // A) * 34
    right = CAND + offset + (A0 + action % A) * 34
    h = tl.load(H + (b * M + m[:, None]) * 16 + d[None, :])
    err = tl.load(ERROR + (b * M + m[:, None]) * 16 + d[None, :])
    logz = tl.load(LOGZ + b * M + m)
    lr = tl.load(left) - logz
    la = tl.load(right) - logz
    br = tl.load(left + 1)
    ba = tl.load(right + 1)
    er = libdevice.exp(lr + br)
    ea = libdevice.exp(la + ba)
    dr = tl.where(
        tl.abs(br) < 0.5,
        libdevice.exp(lr) * libdevice.expm1(br),
        er - libdevice.exp(lr),
    )
    da = tl.where(
        tl.abs(ba) < 0.5,
        libdevice.exp(la) * libdevice.expm1(ba),
        ea - libdevice.exp(la),
    )
    den = (1.0 - dr) + da
    cr = tl.load(left[:, None] + 2 + d[None, :])
    ca = tl.load(right[:, None] + 2 + d[None, :])
    pr = tl.load(left[:, None] + 18 + d[None, :])
    pa = tl.load(right[:, None] + 18 + d[None, :])
    delta = (
        da[:, None] * (ca - h)
        + ea[:, None] * pa
        - dr[:, None] * (cr - h)
        - er[:, None] * pr
    ) / den[:, None]
    gain = tl.sum(2.0 * err * delta - delta * delta, 1)
    total = tl.sum(gain, 0) / M
    safe = tl.min((den > 1.0e-7 * (1.0 + tl.abs(da) + tl.abs(dr))).to(tl.int32), 0)
    tl.store(OUT + b * R * A + action, tl.where(safe != 0, total, float("nan")))


def pools(u, en, z, lm, mask, pairs):
    heads, tiles, m, p = z.shape[:4]
    endpoints = torch.cat([x for pair in pairs for x in pair], -1)
    k = endpoints.size(-1)
    mapping = torch.full_like(mask, -1, dtype=torch.int32)
    mapping.scatter_(
        -1,
        endpoints,
        torch.arange(k, device=z.device, dtype=torch.int32).expand_as(endpoints),
    )
    state, logs, cand = reader_reduce.reader_reduce(
        u,
        en["co"],
        en["A"],
        en["mean"],
        en["detail"],
        z,
        lm,
        mask,
        mapping,
        k,
        64,
        4,
        True,
        1,
        False,
    )
    # Merge the initial selected and all-exact proxy responses once for both partitions.
    weights = logs[:, :, :, :2].softmax(2)
    merged = (weights[..., None] * state[:, :, :, :2]).sum(2)
    h = merged[:, :, 0].contiguous()
    err = (merged[:, :, 1] - h).contiguous()
    logz = logs[:, :, :, 0].logsumexp(2)
    results = []
    offset = 0
    for r, a in pairs:
        nr, na = r.size(-1), a.size(-1)
        gain = torch.empty((heads, tiles, nr, na), device=z.device, dtype=torch.float64)
        _gains[(heads * tiles, nr * na)](
            cand,
            h,
            err,
            logz,
            gain,
            m,
            k,
            nr,
            na,
            offset,
            offset + nr,
            num_warps=4,
            enable_fp_fusion=False,
        )
        results.append(gain)
        offset += nr + na
    if not torch.isfinite(torch.cat([x.flatten() for x in results])).all().item():
        return [
            reader_reduce.compact_scores(u, en, z, lm, mask, r, a).reshape(
                heads, tiles, r.size(-1), a.size(-1)
            )
            for r, a in pairs
        ]
    return results
