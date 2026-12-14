"""Reduce legal swaps using the original compact all-page Reader implementation."""

import os

import torch
from local_experiments.review_v1.ops import haar
from local_experiments.video_runtime_v1 import reader_reduce
from local_experiments.video_runtime_v1.page import encode
from profiling.module_ablation.latent_policy.pair import Swap, proposals


def correct(rt, layer, step, layout, s, basis, rep, ids, risk, probes, logits, *, only_scopes=None, encoding=None):
    anchor, hist, tiles = layout.pages
    nh, nc = layout.slots(rt.budget_fraction, rt.current_share)
    regions = ((anchor, hist, nh, 0), (anchor + hist, tiles, nc, 1))
    if encoding is not None:
        co, A, mean, detail = encoding
    else:
        if os.getenv("TRANSFER_READER_FEATURES") == "1" and s.stats.dtype == torch.bfloat16:
            from hot_sm80 import coefficients
            co, A = coefficients(s, rt.reader, rt.phi)
        else:
            co, A, _ = encode(s, rt.reader, rt.phi, basis.double())
        projected = rep @ basis[:, None]
        mean = projected.mean(2)
        matrix = rt.reader_haar if hasattr(rt, "reader_haar") else haar(rep)
        detail = torch.einsum("ar,hprd->hpad", matrix, projected) / 4
    query = rt.phi.query(probes.float())
    mask = torch.zeros_like(risk, dtype=torch.bool).scatter_(-1, ids, True)
    own = torch.arange(tiles, device=ids.device)[None, :, None] + anchor + hist
    removable = mask.scatter(-1, own.expand(ids.size(0), -1, -1), False)
    last = min(16, (layout.current_tokens - 1) % 64 + 1)
    intervals = (
        [(slice(None), 16)]
        if last == 16
        else [(slice(0, -1), 16), (slice(-1, None), last)]
    )
    batch_policy = (rt.batch_reader_policy and type(rt.scorer) is Swap
                    and rt.scorer.model is not None and rt.candidate_observer is None)
    # Retry and the final GEMV retain their original eight-head groups.
    joint = (batch_policy and only_scopes is None and getattr(rt, "joint_reader", False))
    group_policy = (joint and os.getenv("TRANSFER_GROUP_POLICY") == "1"
                    and os.getenv("TRANSFER_POLICY_FEATURES") == "1")
    batch_heads = ids.size(0) if joint else (8 if batch_policy else 2)
    for first in range(0, ids.size(0), batch_heads):
        hh = slice(first, first + batch_heads)
        en = dict(co=co[hh], A=A[hh], mean=mean[hh], detail=detail[hh])
        for segment, (ix, count) in enumerate(intervals):
            if only_scopes is not None and (first, segment) not in only_scopes:
                continue
            if not ids[hh, ix].numel():
                continue
            rs = risk[hh, ix]
            ms = mask[hh, ix]
            z = logits[hh, ix, :count]
            u = query[hh, ix, :count].contiguous()
            fused_mass = (batch_policy and rt.shared_reader and only_scopes is None
                          and os.getenv("TRANSFER_COMPACT_STATES") == "1"
                          and os.getenv("TRANSFER_INLINE_MASS") == "1")
            strided = (fused_mass and count in (8, 16) and logits.is_contiguous() and z.size(3) <= 1024
                       and os.getenv("TRANSFER_WARP_READER") == "1"
                       and os.getenv("TRANSFER_MERGE_SHARDS") == "1"
                       and os.getenv("TRANSFER_READER_COEFF") == "1")
            if not strided:
                z = z.contiguous()
            if (only_scopes is not None and z.dtype == torch.float32 and z.size(-1) == 4
                    and os.getenv("TRANSFER_DEFER_RETRY") == "1"):
                from retry_scores import log_mass
                lm = log_mass(z)
            else:
                lm = None if fused_mass else z.logsumexp(-1)
            pairs = []
            for start, width, slots, protected in regions:
                nr, na = min(8, slots - protected), min(16, width - slots)
                if min(nr, na) <= 0:
                    continue
                if os.getenv("TRANSFER_PAGE_TOPK") == "1" and width <= 1024:
                    from page_topk import pool
                    first_tile = ix.indices(tiles)[0]
                    pairs.append(pool(rs, ms, start, width, nr, na, protected, first_tile))
                    continue
                reg = slice(start, start + width)
                rr = rs[:, :, reg].masked_fill(~removable[hh, ix, reg], torch.inf)
                aa = rs[:, :, reg].masked_fill(ms[:, :, reg], -torch.inf)
                r = rr.argsort(dim=-1, stable=True)[:, :, :nr] + start
                a = aa.argsort(dim=-1, stable=True, descending=True)[:, :, :na] + start
                pairs.append((r, a))
            if not pairs:
                continue
            if rt.shared_reader and only_scopes is None:
                from swap_gain import pools

                scores = pools(u, en, z, lm, ms, pairs, grouped=batch_policy,
                               capture_checks=getattr(rt, "capture_checks", None), joint=joint)
            elif (only_scopes is not None and len(pairs) == 2
                  and os.getenv("TRANSFER_PAIRED_FALLBACK") == "1"
                  and not reader_reduce.AGG32 and reader_reduce.GROUP == 1 and not reader_reduce.FMA):
                from swap_gain import exact_pools

                scores = exact_pools(u, en, z, lm, ms, pairs)
            else:
                scores = [
                    reader_reduce.compact_scores(u, en, z, lm, ms, r, a).reshape(
                        *rs.shape[:2], r.size(-1), a.size(-1)
                    )
                    for r, a in pairs
                ]
            if (batch_policy and rt.scorer.counts is None and len(pairs) == 2
                    and os.getenv("TRANSFER_COMPACT_POLICY") == "1"
                    and os.getenv("TRANSFER_PAGE_TOPK") == "1" and max(hist, tiles) <= 1024):
                from compact_policy import route
                # The single partial tile uses a different reduction if batched.
                if joint and not (group_policy and rs.size(1) > 1):
                    for start in range(0, ids.size(0), 8):
                        span = slice(start, start + 8)
                        subpairs = [(r[span], a[span]) for r, a in pairs]
                        route(rt.scorer, int(step), rs[span], ms[span], ids[span, ix],
                              subpairs, [g[span] for g in scores], layer, rt.depth, tiles,
                              tuple(h - start for h in rt.special_heads))
                else:
                    route(rt.scorer, int(step), rs, ms, ids[hh, ix], pairs, scores, layer,
                          rt.depth, tiles, tuple(h - first for h in rt.special_heads))
                continue
            gains, removes, adds = [], [], []
            for (r, a), gain in zip(pairs, scores):
                removes.append(r[:, :, :, None].expand_as(gain).flatten(2))
                adds.append(a[:, :, None, :].expand_as(gain).flatten(2))
                gains.append(gain.flatten(2))
            gain, r, a = (torch.cat(parts, -1) for parts in (gains, removes, adds))
            val, j = gain.max(-1, keepdim=True)
            trial = ms.scatter(-1, r.gather(-1, j), False).scatter(
                -1, a.gather(-1, j), True
            )
            readers = torch.where(val > 0, trial, ms)
            if batch_policy:
                chosen = rt.scorer.route(
                    rs, ms, readers, own[:, ix, 0], layer, int(step),
                    anchor_pages=anchor, current_pages=tiles, last_layer=rt.depth - 1,
                    special_heads=tuple(h - first for h in rt.special_heads),
                )
                ordered = (~chosen).int().argsort(dim=-1, stable=True)[..., :ids.size(-1)]
                ids[hh, ix] = torch.where((chosen != ms).any(-1, keepdim=True), ordered, ids[hh, ix])
                continue
            for i in range(rs.size(0)):
                head = first + i
                args = (
                    rs[i : i + 1],
                    ms[i : i + 1],
                    readers[i : i + 1],
                    own[:, ix, 0],
                    layer,
                    int(step),
                )
                kw = dict(
                    anchor_pages=anchor,
                    current_pages=tiles,
                    last_layer=rt.depth - 1,
                    special_heads=tuple(
                        0 if head == h else -1 for h in rt.special_heads
                    ),
                )
                if rt.candidate_observer is not None:
                    rr, aa, legal, features = proposals(*args, **kw)
                    match = (rr[0, :, None, :] == r[i, :, :, None]) & (
                        aa[0, :, None, :] == a[i, :, :, None]
                    )
                    values = (gain[i, :, :, None] * match).sum(1).float()
                    rt.candidate_observer(
                        features, values, legal, layer, head, int(step)
                    )
                chosen = rt.scorer.route(*args, **kw)[0]
                ordered = (
                    (~chosen).int().argsort(dim=-1, stable=True)[:, : ids.size(-1)]
                )
                ids[head, ix] = torch.where(
                    (chosen != ms[i]).any(-1, keepdim=True), ordered, ids[head, ix]
                )
    return ids
