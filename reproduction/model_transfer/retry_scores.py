"""FP64 retry for the paired eight-by-sixteen candidate pools."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib

from local_experiments.video_runtime_v1 import reader_reduce
from local_experiments.video_runtime_v1.scores import exclude_logmass
from hot_sm80 import launch


def log_mass(z):
    out = z.new_empty(z.shape[:-1])
    launch("lse4", (z, out), out.numel())
    return out


@triton.jit
def _early(DEN, H, E, CAND, MAX, OUT, FLAGS, M: tl.constexpr):
    action = tl.program_id(0)
    b = action // 128
    r = (action // 16) % 8
    a = action % 16
    m = tl.arange(0, M)
    d = tl.arange(0, 16)
    i = b * M + m
    den = tl.load(DEN + i * 128 + action % 128)
    hr = tl.load(H + i[:, None] * 16 + d[None, :])
    error = tl.load(E + i[:, None] * 16 + d[None, :])
    rptr = CAND + (i * 24 + r) * 34
    aptr = CAND + (i * 24 + 8 + a) * 34
    lr = tl.load(rptr)
    br = tl.load(rptr + 1)
    la = tl.load(aptr)
    ba = tl.load(aptr + 1)
    cr = tl.load(rptr[:, None] + d[None, :] + 2)
    pr = tl.load(rptr[:, None] + d[None, :] + 18)
    ca = tl.load(aptr[:, None] + d[None, :] + 2)
    pa = tl.load(aptr[:, None] + d[None, :] + 18)
    xer = lib.exp(lr + br - den)
    xar = lib.exp(lr - den)
    xea = lib.exp(la + ba - den)
    xaa = lib.exp(la - den)
    dr = tl.where(
        tl.abs(br) < 0.5,
        xar * lib.expm1(tl.minimum(tl.maximum(br, -0.5), 0.5)),
        xer - xar,
    )
    da = tl.where(
        tl.abs(ba) < 0.5,
        xaa * lib.expm1(tl.minimum(tl.maximum(ba, -0.5), 0.5)),
        xea - xaa,
    )
    delta = (
        da[:, None] * (ca - hr)
        + xea[:, None] * pa
        - (dr[:, None] * (cr - hr) + xer[:, None] * pr)
    )
    finite = tl.abs(delta) < float("inf")
    bad = (tl.load(MAX + i) - den > 80) | (tl.sum(finite.to(tl.int32), 1) != 16)
    gain = 2 * tl.sum(error * delta, 1) - tl.sum(delta * delta, 1)
    tl.store(OUT + action, tl.sum(gain, 0) / M)
    tl.store(FLAGS + action, tl.sum(bad.to(tl.int32), 0) > 0)


def early(den, h, e, cand, maximum):
    b, m = cand.shape[:2]
    out = cand.new_empty(b, 8, 16)
    invalid = torch.empty_like(out, dtype=torch.bool)
    _early[(b * 128,)](
        den,
        h.contiguous(),
        e.contiguous(),
        cand,
        maximum,
        out,
        invalid,
        m,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out, invalid


def denominator(lb, cand, r):
    lr, br = cand[:, :, :r, 0], cand[:, :, :r, 1]
    la, ba = cand[:, :, r:, 0], cand[:, :, r:, 1]
    er = lr + br
    ea = la + ba
    rx = exclude_logmass(er)
    ax = exclude_logmass(la)
    den = torch.logaddexp(lb[:, :, None, None], rx[:, :, :, None])
    den = torch.logaddexp(den, ax[:, :, None, :])
    den = torch.logaddexp(den, lr[:, :, :, None])
    den = torch.logaddexp(den, ea[:, :, None, :])
    return den


def paired(u, en, z, lm, mask, mapping, ns):
    """Use the shared FP64 response once, then check both legal swap pools."""
    from hot_sm80 import precise

    heads, tiles, m = z.shape[:3]
    batch = heads * tiles
    state = z.new_empty((batch, m, ns, 2, 16), dtype=torch.float64)
    logs = state.new_empty(batch, m, ns, 5)
    cand = state.new_empty(2, batch, m, 24, 34)
    precise(u, en, z, lm, mask, mapping, state, logs, cand, 24, short=True)
    weights = logs[..., :2].softmax(2)
    merged = (weights[..., None] * state).sum(2)
    h = merged[:, :, 0].contiguous()
    error = merged[:, :, 1] - h
    maximum = logs[..., 4].amax(2)
    out = state.new_empty(2, batch, 8, 16)
    invalid = torch.empty_like(out, dtype=torch.bool)
    for part in range(2):
        lb = logs[..., 2 + part].logsumexp(2)
        den = denominator(lb, cand[part], 8)
        launch("precise_score", (den, h, error, cand[part], maximum,
                                 out[part], invalid[part]), batch)
    # Any unsafe action requires the original independent background vectors.
    if invalid.any().item():
        return None
    return list(out.view(2, heads, tiles, 8, 16).unbind())


def compact(state, logs, cand, r, a):
    # Usually every delta is finite even when the faster FP32 Reader
    # requested an FP64 retry. In this case only the excluded log masses
    # are needed. Preserve the full reference for difficult actions.
    if (r, a, cand.size(1)) != (8, 16, 16):
        return reader_reduce.compact_from_states(state, logs, cand, r, a)
    logs = logs.double()
    weights = logs[..., :3].softmax(2)
    merged = (weights[..., None] * state.double()).sum(2)
    h = merged[:, :, 0]
    e = merged[:, :, 1] - h
    lb = logs[:, :, :, 2].logsumexp(2)
    maximum = logs[:, :, :, 3].amax(2)
    den = denominator(lb, cand, r)
    out, invalid = early(den, h, e, cand, maximum)
    if invalid.any().item():
        return reader_reduce.compact_from_states(state, logs, cand, r, a)
    return out
