"""Resolve the three learned swap proposals without materializing candidate page masks."""

import os

import torch
import triton
import triton.language as tl

from profiling.module_ablation.latent_policy.pair import proposal_features


@triton.jit
def _actions(
    G0,
    G1,
    R0,
    A0,
    R1,
    A1,
    M,
    R,
    A,
    OK,
    T: tl.constexpr,
    P: tl.constexpr,
    MS0: tl.constexpr,
    MS1: tl.constexpr,
    NR0: tl.constexpr,
    NA0: tl.constexpr,
    NR1: tl.constexpr,
    NA1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    m = M + (row // T) * MS0 + (row % T) * MS1
    i = tl.arange(0, BLOCK)
    n0 = NR0 * NA0
    n1 = NR1 * NA1
    x = tl.load(G0 + row * n0 + i, i < n0, other=-float("inf"))
    y = tl.load(G1 + row * n1 + i - n0, (i >= n0) & (i < n0 + n1), other=-float("inf"))
    # torch.max chooses the first tied pair; a NaN disables the Reader action.
    g = tl.where(i < n0, x, y)
    peak = tl.max(g, 0)
    j = tl.min(tl.where((g == peak) & (i < n0 + n1), i, BLOCK), 0)
    positive = (peak > 0) & (tl.sum((g != g).to(tl.int32), 0) == 0)
    # The first pool entries are precisely the two regional min/max proposals
    # for finite Risk. Nonfinite Risk makes the calibrated score NaN, hence no swap.
    r0 = tl.load(R0 + row * NR0)
    a0 = tl.load(A0 + row * NA0)
    r1 = tl.load(R1 + row * NR1)
    a1 = tl.load(A1 + row * NA1)
    if j < n0:
        rr = tl.load(R0 + row * NR0 + j // NA0)
        aa = tl.load(A0 + row * NA0 + j % NA0)
    else:
        k = tl.minimum(j - n0, n1 - 1)
        rr = tl.load(R1 + row * NR1 + k // NA1)
        aa = tl.load(A1 + row * NA1 + k % NA1)
    removed = positive & (rr != aa) & tl.load(m + rr)
    added = positive & ~tl.load(m + aa)
    off = row * 3
    tl.store(R + off, r0)
    tl.store(R + off + 1, r1)
    tl.store(R + off + 2, tl.where(removed, rr, 0))
    tl.store(A + off, a0)
    tl.store(A + off + 1, a1)
    tl.store(A + off + 2, tl.where(added, aa, 0))
    # Both pools are present only if there are legal removals and additions.
    tl.store(OK + off, True)
    tl.store(OK + off + 1, True)
    tl.store(OK + off + 2, removed & added)


@triton.jit
def _apply(
    M,
    IDS,
    R,
    A,
    VAL,
    J,
    T: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    MS0: tl.constexpr,
    MS1: tl.constexpr,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(VAL + row) > 0:
        j = tl.load(J + row)
        r = tl.load(R + 3 * row + j)
        a = tl.load(A + 3 * row + j)
        p = tl.arange(0, BLOCK)
        mask = tl.load(M + (row // T) * MS0 + (row % T) * MS1 + p, p < P, other=False)
        selected = ((mask & (p != r)) | (p == a)).to(tl.int32)
        # Only a changed row is rewritten. Stable selected-first order is page ID order.
        rank = tl.cumsum(selected, 0) - 1
        tl.store(
            IDS + (row // T) * IS0 + (row % T) * IS1 + rank,
            p,
            (selected != 0) & (rank < K),
        )


def route(
    scorer, step, risk, mask, ids, pairs, scores, layer, depth, tiles, special_heads
):
    (r0, a0), (r1, a1) = pairs
    g0, g1 = scores
    h, t, p = mask.shape
    r = torch.empty((h, t, 3), device=ids.device, dtype=torch.long)
    a = torch.empty_like(r)
    ok = torch.empty_like(r, dtype=torch.bool)
    n = r0.size(-1) * a0.size(-1) + r1.size(-1) * a1.size(-1)
    _actions[(h * t,)](
        g0.contiguous(),
        g1.contiguous(),
        r0,
        a0,
        r1,
        a1,
        mask,
        r,
        a,
        ok,
        t,
        p,
        *mask.stride()[:2],
        r0.size(-1),
        a0.size(-1),
        r1.size(-1),
        a1.size(-1),
        triton.next_power_of_2(n),
    )
    fraction = getattr(scorer, "graph_layer_fraction", None)
    if os.getenv("TRANSFER_POLICY_FEATURES") == "1":
        from policy_features import normalized

        mu, sd, w = scorer.model[step]
        features = normalized(
            risk, r, a, ok, layer, tiles, depth - 1, special_heads, fraction, mu, sd
        )
        if h > 8:
            # Keep the original eight-head GEMV shape and FP32 accumulation order.
            score = features.new_empty(h, t, 3)
            for block, out in zip(features.split(8), score.split(8)):
                torch.mv(block.view(-1, 10), w[:-1], out=out.view(-1))
            score.add_(w[-1])
        else:
            score = features @ w[:-1] + w[-1]
        val, j = score.masked_fill(~ok, -torch.inf).max(-1, keepdim=True)
    else:
        f = proposal_features(
            risk, r, a, ok, layer, tiles, depth - 1, special_heads, fraction
        )
        val, j = scorer.best_action(step, f, ok)
    _apply[(h * t,)](
        mask,
        ids,
        r,
        a,
        val,
        j,
        t,
        p,
        ids.size(-1),
        *mask.stride()[:2],
        *ids.stride()[:2],
        triton.next_power_of_2(p),
    )
