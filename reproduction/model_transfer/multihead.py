"""Native multi-head launches for the BF16 transfer models."""

from functools import lru_cache
import os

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


def summary_slice(summary, start, stop=None):
    return Summary(*(getattr(summary, name)[:, start:stop] for name in Summary.__dataclass_fields__))


def reserve_current(hist, pages):
    fields = []
    for name in Summary.__dataclass_fields__:
        src = getattr(hist, name)
        dst = src.new_empty((src.size(0), src.size(1) + pages, *src.shape[2:]))
        dst[:, :src.size(1)].copy_(src)
        fields.append(dst)
    return Summary(*fields)


def summarize(model, k, v, lengths, current, *, out=None):
    """Use the Page64 kernel on full pages, native count-aware pooling on tails."""
    parts = []
    start = 0
    first_page = 0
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
            native_features = None
            if (os.getenv("TRANSFER_PAGE_FEATURES") == "1" and heads in (24, 40)
                    and k.stride()[1:] == v.stride()[1:] == (heads * 128, 128, 1)):
                from hot_sm80 import page_features
                native_features = page_features
            parts.append(
                summary_moments.build(
                    model,
                    pages(k, start, full),
                    pages(v, start, full),
                    cheap=current,
                    fuse_stats=True,
                    project_features=True,
                    feature_page=True,
                    native_features=native_features,
                    late_v=not current and os.getenv("TRANSFER_LATE_V") == "1",
                    cuda_pool=os.getenv("TRANSFER_POOL_PROJECTED") == "1",
                    out=summary_slice(out, first_page, first_page + full) if out is not None else None,
                )
            )
        if (tail == 8 and current and out is not None and heads == 40
                and os.getenv("TRANSFER_INLINE_TAIL") == "1"
                and not torch.backends.cuda.matmul.allow_tf32
                and k.is_contiguous() and v.is_contiguous()):
            from tail_summary import inline_current
            offset = start + full * 64
            last_page = first_page + full
            inline_current(model, k[:, offset:offset+8], v[:, offset:offset+8],
                           summary_slice(out, last_page, last_page + 1))
        elif tail:
            offset = start + full * 64

            graph = os.getenv("TRANSFER_GRAPH_TAIL") == "1"
            stage = graph and not current and os.getenv("TRANSFER_STAGE_TAIL") == "1"

            def last(x):
                raw = x[0, offset : offset + tail].permute(1, 0, 2)
                if stage:
                    return raw[:, None]
                return torch.nn.functional.pad(raw, (0, 0, 0, 64 - tail))[:, None]

            valid = None if stage else torch.arange(64, device=k.device)[None] < tail
            if graph:
                from tail_summary import summarize_tail
                parts.append(summarize_tail(model, last(k), last(v), valid, current, tail))
            else:
                parts.append(build(model, last(k), last(v), valid, int(current))[0])
            if out is not None:
                for name in Summary.__dataclass_fields__:
                    getattr(out, name)[:, first_page + full:first_page + full + 1].copy_(getattr(parts[-1], name))
        start += length
        first_page += full + bool(tail)
    if out is not None:
        return out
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
    PAGE_BLOCK: tl.constexpr = 16,
    SCALE_BIAS=None,
    PLANE_STATS: tl.constexpr = False,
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
        PAGE_BLOCK,
        False,
        True,
        True,
        False,
        True,
        0,
        FRAC,
        LAST_M,
        SCALE_BIAS,
        PLANE_STATS,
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


def select(q, s, theta, layout, fraction, share, *, fused_risk=False, keep_logits=True,
           logits_out=None, encoded_summary=None):
    anchor, history, tiles = layout.pages
    heads, p = s.keys.shape[:2]
    pos, index, sizes, logsize, uniform, anchors = geometry(layout, q.device)
    tuned_risk = os.getenv("TRANSFER_RISK_PROBES") == "1"
    fused_inputs = (tuned_risk and os.getenv("TRANSFER_RISK_INPUT") == "1"
                    and q.dtype == torch.bfloat16 and q.stride(-1) == 1)
    if fused_inputs:
        from hot_sm80 import gather
        probes, q2, qn = gather(q, index)
    elif tuned_risk:
        from risk_probes import gather
        probes = gather(q, index)
    else:
        probes = q[0, index.flatten()].transpose(0, 1).contiguous()
    plane_stats = os.getenv("TRANSFER_RISK_LAYOUT") == "1"
    # With no Reader the scaled scores are used once; recompute the scale and
    # bias in the Risk tile to remove the normalization kernel's large store.
    raw = fused_risk and plane_stats and not keep_logits
    joint = (raw and fused_inputs and encoded_summary is not None
             and s.stats.dtype == torch.bfloat16 and theta.dtype == torch.float32
             and (heads, p, q.size(1)) in ((24, 441, 7040), (40, 518, 4680)))
    if joint:
        logits = None
    elif (fused_inputs and fused_risk and plane_stats and p <= 1024
            and os.getenv("TRANSFER_PROBE_MM") == "1"):
        from hot_sm80 import scaled_probes
        logits, norm = scaled_probes(probes, s.keys, logsize, logits_out)
        raw = False
    else:
        logits = torch.bmm(probes, s.keys.flatten(1, 2).transpose(1, 2),
                           out_dtype=torch.float32, out=logits_out)
        logits = logits.view(heads, tiles, 16, p, 4)
        if raw and 256 < p <= 1024 and os.getenv("TRANSFER_RISK_NORM") == "1":
            from hot_sm80 import launch
            norm = logits.new_empty((heads, tiles, 16, 2))
            launch("risk_norm", (logits, logsize, norm), heads * tiles * 16, p, heads)
        elif fused_risk:
            norm = risk_online.scale_and_normalize(logits, logsize, write_logits=not raw)
        else:
            logits.mul_(128**-0.5).add_(logsize)
            norm = risk_online.matched_normalizer(logits)
    probes = probes.view(heads, tiles, 16, 128)
    if not fused_inputs:
        pf = probes.float()
        q2 = pf.square().unflatten(-1, (8, 16)).sum(-1) / 128
        qn = pf.norm(dim=-1) / (128**0.5)
    bp = s.stats[:, :, 1, 11].float()
    bound = bp + bp.amax(-1, keepdim=True)
    risk = torch.empty((heads, tiles, p), device=q.device, dtype=torch.float32)
    # The 40-head CausVid full window favors 8 pages per block on A100.
    narrow_tile = tuned_risk and heads == 40 and p == 518
    page_block = 8 if narrow_tile else 16
    warps = 2 if narrow_tile else (4 if tuned_risk else 8)
    stats = s.stats.permute(0, 3, 1, 2).contiguous() if plane_stats else s.stats
    last = min(16, (q.size(1) - 1) % 64 + 1)
    if joint:
        from hot_sm80 import launch
        fields = (probes, encoded_summary, q2, qn, stats, theta.contiguous(), bound, uniform, logsize, risk)
        name = "local_risk" if os.getenv("TRANSFER_LOCAL_RISK") == "1" else "joint_risk"
        if narrow_tile and os.getenv("TRANSFER_SPLIT_RISK") == "1":
            name = "tail6_risk" if os.getenv("TRANSFER_RISK_TAIL6") == "1" else "split_risk"
        launch(name, fields, heads, tiles, p)
    elif (fused_inputs and plane_stats and stats.dtype == torch.bfloat16
            and os.getenv("TRANSFER_RISK_COLS") == "1"):
        from hot_sm80 import launch, query_first
        fields = (q2, qn, logits, norm, stats, theta.contiguous(), bound, risk, uniform, logsize)
        launch("risk_columns", fields, heads, tiles, p, last, int(raw), query_first())
    else:
        _risk[(heads * tiles, triton.cdiv(p, page_block))](
            q2,
            qn,
            logits,
            norm,
            stats,
            theta.contiguous(),
            bound,
            risk,
            uniform,
            tiles,
            p,
            last,
            PAGE_BLOCK=page_block,
            SCALE_BIAS=logsize if raw else None,
            PLANE_STATS=plane_stats,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    nh, nc = layout.slots(fraction, share)
    if os.getenv("TRANSFER_PAGE_TOPK") == "1" and max(anchor, history, tiles) <= 1024:
        from page_topk import initial
        return initial(risk, anchor, history, tiles, nh, nc), risk, probes, logits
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


def history_summary(model, k, v, layout, previous=None):
    lengths = layout.lengths[:-1]
    if previous is not None:
        old_layout, old = previous
        n = layout.current_tokens
        # Only complete blocks between the shifted prefix and the last clean
        # commit survive unchanged in the CausVid post-RoPE KV cache.
        retained = layout.history_tokens // n - 1
        if (retained > 0 and old_layout.current_tokens == n
                and old_layout.anchor_tokens == layout.anchor_tokens
                and old_layout.history_tokens % n == layout.history_tokens % n
                and retained <= old_layout.history_tokens // n):
            pages = retained * ((n + 63) // 64)
            prefix = summarize(model, k, v, lengths[:2], False)
            stable = Summary(*(getattr(old, name)[:, -pages:] for name in Summary.__dataclass_fields__))
            newest = summarize(model, k[:, -n:], v[:, -n:], (n,), False)
            return join((prefix, stable, newest))
    return summarize(model, k, v, lengths, False)


def early_encode(s):
    from packed import encode_summary
    return encode_summary(s)


def attention(rt, q, k, v, layer, chunk, step, layout):
    model, theta, basis = rt.parameters[layer]
    cached = rt.history.get(layer)
    hist_len = k.size(1) - q.size(1)
    if cached is None or cached[0] != chunk:
        previous = None
        if rt.reuse_history and cached is not None and cached[0] == chunk - 1:
            previous = cached[1:3]
        hist = history_summary(model, k[:, :hist_len], v[:, :hist_len], layout, previous)
        rt.history[layer] = (chunk, layout, hist)
    else:
        hist = cached[2]
    if os.getenv("TRANSFER_DIRECT_SUMMARY") == "1":
        history_pages = hist.keys.size(1)
        entry = rt.history[layer]
        if len(entry) == 3:
            s = reserve_current(hist, layout.pages[-1])
            rt.history[layer] = (chunk, layout, summary_slice(s, 0, history_pages), s)
        else:
            s = entry[3]
        summarize(model, k[:, hist_len:], v[:, hist_len:], (q.size(1),), True,
                  out=summary_slice(s, history_pages))
    else:
        cur = summarize(model, k[:, hist_len:], v[:, hist_len:], (q.size(1),), True)
        s = join((hist, cur))
    sizes = geometry(layout, q.device)[2]
    active = layer in rt.layers and step != "clean"
    pack_io = os.getenv("TRANSFER_PACK_IO") == "1"
    encoded = None
    # The Reader needs the full logit matrix. In ordinary full-window calls
    # both Risk and attention can read the same interleaved K representatives.
    if (os.getenv("TRANSFER_JOINT_RISK") == "1" and not active and rt.packed_sm80
            and rt.fused_risk and not rt.own_scale and not pack_io
            and (q.size(2), sizes.size(0), q.size(1)) in ((24, 441, 7040), (40, 518, 4680))):
        encoded = early_encode(s)
    destination = None
    if active and os.getenv("TRANSFER_DIRECT_LOGITS") == "1" and os.getenv("TRANSFER_GRAPH_READER") == "1":
        from graph_reader import logits_buffer
        destination = logits_buffer(rt, layout, q.device)
    ids, risk, probes, logits = select(
        q, s, theta, layout, rt.budget_fraction, rt.current_share, fused_risk=rt.fused_risk,
        keep_logits=active, logits_out=destination, encoded_summary=encoded,
    )
    if active:
        if os.getenv("TRANSFER_READER_VALUES") == "1":
            from transfer_pointwise import values
            changed = s
            if os.getenv("TRANSFER_CURRENT_VALUES") == "1":
                from graph_reader import decoded_slice
                changed = decoded_slice(rt, layer, layout, s)
            rep = values(changed, model.basis)
        else:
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

        if os.getenv("TRANSFER_GRAPH_READER") == "1" and rt.batch_reader_policy and rt.shared_reader and rt.candidate_observer is None:
            from graph_reader import graph_correct
            correct = graph_correct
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
    pad = (-q.size(1)) % 64
    if os.getenv("TRANSFER_QUERY_COPY") == "1":
        if pad:
            qp = q.new_empty(1, q.size(1) + pad, *q.shape[2:])
            qp[:, :-pad].copy_(q)
            qp[:, -pad:].zero_()
        else:
            qp = q.contiguous()
    else:
        qp = q.contiguous() if pack_io and not pad else torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad)).contiguous()
    if rt.packed_sm80 and 17 <= sizes.size(0) <= 1024 and ids.size(-1) <= 128:
        from packed import prepare

        aligned8 = (os.getenv("TRANSFER_ALIGNED8") == "1"
                    and all(n % 8 == 0 for n in layout.lengths))
        if rt.cache_packed_history:
            # Within a chunk only the current denoising/clean KV changes.
            keep = layer <= getattr(rt, "packed_cache_last_layer", rt.depth - 1)
            if (os.getenv("TRANSFER_NATIVE_ALL") == "1" and not rt.own_scale
                    and ((q.size(2) == 24 and aligned8 and os.getenv("TRANSFER_NATIVE_5B") == "1")
                         or (q.size(2) == 40 and layout.pages[0] >= 24
                             and os.getenv("TRANSFER_NATIVE_KV") == "1"))):
                keep = False
            packed = rt.page_packs.setdefault(layer, []) if keep else None
            run = prepare(qp, k, v, s, model.basis, ids, sizes, mask=mask,
                          cache=packed, version=chunk, current_pages=current, fast_pack=True,
                          own_scale=rt.own_scale, joint_pack=rt.own_scale or pack_io,
                          anchor_pages=layout.pages[0], aligned8=aligned8, encoded_summary=encoded)
            if keep and step == "clean":
                del rt.page_packs[layer]
        else:
            run = prepare(qp, k, v, s, model.basis, ids, sizes, mask=mask,
                          own_scale=rt.own_scale, joint_pack=rt.own_scale or pack_io,
                          anchor_pages=layout.pages[0], aligned8=aligned8, encoded_summary=encoded)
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
