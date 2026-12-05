"""Native multi-head launches for the BF16 transfer models."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from local_experiments.review_v1.ops import Summary
from local_experiments.video_runtime_v1 import risk_online, summary_moments
from local_experiments.video_runtime_v1.page import encode
from local_experiments.video_runtime_v1.stream_attention import (
    mixed_attention,
    full_values,
)
from summary import build


def join(parts):
    return Summary(
        *(
            torch.cat([getattr(s, field) for s in parts], dim=1)
            for field in Summary.__dataclass_fields__
        )
    )


def summarize(model, k, v, lengths, current):
    """Use the Page64 kernel on full pages, native count-aware pooling on tails."""
    parts = []
    start = 0
    for length in lengths:
        full, tail = divmod(length, 64)
        heads = k.shape[2]

        def pages(x, offset, count):
            return (
                x[0, offset : offset + 64 * count]
                .reshape(count, 64, heads, 128)
                .permute(2, 0, 1, 3)
            )

        if full:
            parts.append(
                summary_moments.build(
                    model,
                    pages(k, start, full),
                    pages(v, start, full),
                    cheap=current,
                    fuse_stats=True,
                    project_features=True,
                    feature_page=True,
                )
            )
        if tail:
            offset = start + full * 64

            def last(x):
                raw = x[0, offset : offset + tail].permute(1, 0, 2)
                return torch.nn.functional.pad(raw, (0, 0, 0, 64 - tail))[:, None]

            valid = torch.arange(64, device=k.device)[None] < tail
            parts.append(build(model, last(k), last(v), valid, int(current))[0])
        start += length
    return join(parts) if len(parts) > 1 else parts[0]


@triton.jit
def _risk(
    Q2,
    QN,
    Z,
    NORM,
    ST,
    TH,
    C,
    OUT,
    FRAC,
    T: tl.constexpr,
    P: tl.constexpr,
    LAST_M: tl.constexpr,
):
    risk_online._risk_tile(
        tl.program_id(0),
        Q2,
        QN,
        Z,
        NORM,
        ST,
        TH,
        C,
        OUT,
        T,
        16,
        P,
        16,
        False,
        True,
        True,
        False,
        True,
        0,
        FRAC,
        LAST_M,
    )


@lru_cache(maxsize=12)
def geometry(layout, device):
    anchor, _, tiles = layout.pages
    pos = torch.arange(tiles, device=device)
    length = (layout.current_tokens - 64 * pos).clamp_max(64)
    m = length.clamp_max(16)
    index = (
        (
            torch.arange(16, device=device)
            * (length[:, None] - 1)
            / (m[:, None] - 1).clamp_min(1)
        )
        .round()
        .long()
    )
    index = 64 * pos[:, None] + index.minimum(length[:, None] - 1)
    sizes = torch.cat(
        [
            (n - torch.arange((n + 63) // 64 * 4, device=device) * 16).clamp(0, 16)
            for n in layout.lengths
        ]
    ).reshape(-1, 4)
    return (
        pos,
        index,
        sizes,
        sizes.float().log(),
        sizes / sizes.sum(-1, keepdim=True),
        torch.arange(anchor, device=device),
    )


def select(q, s, theta, layout, fraction, share, *, fused_risk=False):
    anchor, history, tiles = layout.pages
    heads, p = s.keys.shape[:2]
    pos, index, sizes, logsize, uniform, anchors = geometry(layout, q.device)
    probes = q[0, index.flatten()].transpose(0, 1).contiguous()
    logits = torch.bmm(
        probes, s.keys.flatten(1, 2).transpose(1, 2), out_dtype=torch.float32
    )
    logits = logits.view(heads, tiles, 16, p, 4)
    if fused_risk:
        norm = risk_online.scale_and_normalize(logits, logsize)
    else:
        logits.mul_(128**-0.5).add_(logsize)
        norm = risk_online.matched_normalizer(logits)
    probes = probes.view(heads, tiles, 16, 128)
    pf = probes.float()
    q2 = pf.square().unflatten(-1, (8, 16)).sum(-1) / 128
    qn = pf.norm(dim=-1) / (128**0.5)
    bp = s.stats[:, :, 1, 11].float()
    bound = bp + bp.amax(-1, keepdim=True)
    risk = torch.empty((heads, tiles, p), device=q.device, dtype=torch.float32)
    _risk[(heads * tiles, triton.cdiv(p, 16))](
        q2,
        qn,
        logits,
        norm,
        s.stats,
        theta.contiguous(),
        bound,
        risk,
        uniform,
        tiles,
        p,
        min(16, (q.size(1) - 1) % 64 + 1),
        num_warps=8,
        enable_fp_fusion=False,
    )
    nh, nc = layout.slots(fraction, share)
    hr = (
        risk[:, :, anchor : anchor + history].argsort(
            dim=-1, descending=True, stable=True
        )[:, :, :nh]
        + anchor
    )
    cr = risk[:, :, -tiles:].scatter(
        -1, pos[None, :, None].expand(heads, -1, -1), torch.inf
    )
    cr = cr.argsort(dim=-1, descending=True, stable=True)[:, :, :nc] + anchor + history
    ids = torch.cat((anchors.expand(heads, tiles, -1), hr, cr), -1)
    return ids, risk, probes, logits


def attention(rt, q, k, v, layer, chunk, step, layout):
    model, theta, basis = rt.parameters[layer]
    cached = rt.history.get(layer)
    hist_len = k.size(1) - q.size(1)
    if cached is None or cached[0] != chunk:
        hist = summarize(
            model, k[:, :hist_len], v[:, :hist_len], layout.lengths[:-1], False
        )
        rt.history[layer] = (chunk, hist)
    else:
        _, hist = cached
    cur = summarize(model, k[:, hist_len:], v[:, hist_len:], (q.size(1),), True)
    s = join((hist, cur))
    sizes = geometry(layout, q.device)[2]
    ids, risk, probes, logits = select(
        q, s, theta, layout, rt.budget_fraction, rt.current_share, fused_risk=rt.fused_risk
    )
    active = layer in rt.layers and step != "clean"
    if active:
        rep = full_values(s, model.basis)
    nh, nc = layout.slots(rt.budget_fraction, rt.current_share)
    _, history, current = layout.pages
    if (
        active
        and rt.compact_reader
        and min(16, (q.size(1) - 1) % 64 + 1) in (1, 2, 4, 8, 16)
        and min(nh, nc - 1, history - nh, current - nc) >= 2
    ):
        from multihead_correction import correct

        ids = correct(rt, layer, step, layout, s, basis, rep, ids, risk, probes, logits)
    elif active:
        from batched_correction import route

        # The trained swap policy interprets head features in native single-head coordinates.
        for head in range(q.size(2)):
            sh = Summary(
                *(getattr(s, f)[head : head + 1] for f in Summary.__dataclass_fields__)
            )
            co, A, _ = encode(sh, rt.reader, rt.phi, basis[head : head + 1].double())
            projected = rep[head] @ basis[head]
            tiles = ids.size(1)
            tail = q.size(1) % 64
            stop = tiles - 1 if 0 < tail < 16 else tiles
            starts = list(range(0, stop, 8))
            for first, end, count in [(i, min(i + 8, stop), 16) for i in starts] + (
                [(stop, tiles, tail)] if stop < tiles else []
            ):
                ix = slice(first, end)
                ids[head, ix] = route(
                    rt,
                    probes[head, ix, :count],
                    risk[head, ix],
                    ids[head, ix],
                    torch.arange(first, end, device=q.device),
                    sh,
                    sizes,
                    projected,
                    (co, A),
                    layout,
                    layer,
                    head,
                    step,
                )
    del probes, logits
    mask = torch.zeros_like(risk, dtype=torch.bool).scatter_(-1, ids, True)
    del risk
    qp = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, (-q.size(1)) % 64)).contiguous()
    if rt.packed_sm80 and 17 <= sizes.size(0) <= 1024 and ids.size(-1) <= 128:
        from packed import prepare

        if rt.cache_packed_history:
            # Within a chunk only the current denoising/clean KV changes.
            packed = rt.page_packs.setdefault(layer, [])
            run = prepare(qp, k, v, s, model.basis, ids, sizes, mask=mask,
                          cache=packed, version=chunk, current_pages=current, fast_pack=True,
                          own_scale=rt.own_scale, joint_pack=rt.own_scale)
            if step == "clean":
                del rt.page_packs[layer]
        else:
            run = prepare(qp, k, v, s, model.basis, ids, sizes, mask=mask,
                          own_scale=rt.own_scale, joint_pack=rt.own_scale)
        result, _ = run()
        return result[:, : q.size(1)]
    pk, valid = layout.pack(k)
    pv, _ = layout.pack(v)
    if not active:
        rep = full_values(s, model.basis)
    result = mixed_attention(
        qp,
        pk.flatten(1, 2),
        pv.flatten(1, 2),
        s,
        rep,
        ids,
        mask,
        rt.mixed_workspace,
        valid=valid,
        sizes=sizes,
    )
    return result[:, : q.size(1)].clone()
