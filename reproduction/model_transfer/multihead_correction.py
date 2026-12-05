"""Reduce legal swaps using the original compact all-page Reader implementation."""

import torch
from local_experiments.review_v1.ops import haar
from local_experiments.video_runtime_v1 import reader_reduce
from local_experiments.video_runtime_v1.page import encode
from profiling.module_ablation.latent_policy.pair import proposals


def correct(rt, layer, step, layout, s, basis, rep, ids, risk, probes, logits):
    anchor, hist, tiles = layout.pages
    nh, nc = layout.slots(rt.budget_fraction, rt.current_share)
    regions = ((anchor, hist, nh, 0), (anchor + hist, tiles, nc, 1))
    co, A, _ = encode(s, rt.reader, rt.phi, basis.double())
    projected = rep @ basis[:, None]
    mean = projected.mean(2)
    detail = torch.einsum("ar,hprd->hpad", haar(rep), projected) / 4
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
    for first in range(0, ids.size(0), 2):
        hh = slice(first, first + 2)
        en = dict(co=co[hh], A=A[hh], mean=mean[hh], detail=detail[hh])
        for ix, count in intervals:
            if not ids[hh, ix].numel():
                continue
            rs = risk[hh, ix]
            ms = mask[hh, ix]
            z = logits[hh, ix, :count].contiguous()
            u = query[hh, ix, :count].contiguous()
            lm = z.logsumexp(-1)
            pairs = []
            for start, width, slots, protected in regions:
                nr, na = min(8, slots - protected), min(16, width - slots)
                if min(nr, na) <= 0:
                    continue
                reg = slice(start, start + width)
                rr = rs[:, :, reg].masked_fill(~removable[hh, ix, reg], torch.inf)
                aa = rs[:, :, reg].masked_fill(ms[:, :, reg], -torch.inf)
                r = rr.argsort(dim=-1, stable=True)[:, :, :nr] + start
                a = aa.argsort(dim=-1, stable=True, descending=True)[:, :, :na] + start
                pairs.append((r, a))
            if not pairs:
                continue
            if rt.shared_reader:
                from swap_gain import pools

                scores = pools(u, en, z, lm, ms, pairs)
            else:
                scores = [
                    reader_reduce.compact_scores(u, en, z, lm, ms, r, a).reshape(
                        *rs.shape[:2], r.size(-1), a.size(-1)
                    )
                    for r, a in pairs
                ]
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
