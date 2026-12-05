"""Score legal current/history swaps for a batch of Q64 tiles of one head."""

import torch

from local_experiments.video_runtime_v1.page import read
from local_experiments.video_runtime_v1.scores_action import grouped_action_scores
from profiling.module_ablation.latent_policy.pair import proposals


def route(
    rt, probes, risk, ids, pos, s, n, projected, encoding, layout, layer, head, step
):
    # Each probe row in this call is real (the short final tile is called separately).
    anchor, history, current = layout.pages
    nh, nc = layout.slots(rt.budget_fraction, rt.current_share)
    own = pos + anchor + history
    mask = torch.zeros_like(risk, dtype=torch.bool).scatter_(1, ids, True)
    rp, beta = read(probes[None], *encoding, rt.phi)
    logits = probes.float() @ s.keys[0].flatten(0, 1).float().T / 128**0.5
    logits = logits.reshape(*probes.shape[:2], -1, 4) + n.float().log()
    center = (logits.softmax(-1).unsqueeze(-2) @ projected).squeeze(-2)
    lm = logits.logsumexp(-1)
    scores, removes, adds = [], [], []
    for start, width, slots, protected in (
        (anchor, history, nh, 0),
        (anchor + history, current, nc, 1),
    ):
        nr, na = min(8, slots - protected), min(16, width - slots)
        if nr <= 0 or na <= 0:
            continue
        region = slice(start, start + width)
        removable = mask.scatter(1, own[:, None], False)[:, region]
        rv = risk[:, region].masked_fill(~removable, torch.inf)
        av = risk[:, region].masked_fill(mask[:, region], -torch.inf)
        r = rv.argsort(stable=True)[:, :nr] + start
        a = av.argsort(descending=True, stable=True)[:, :na] + start
        probes_per_tile = probes.size(1)
        if min(nr, na) == 1 or probes_per_tile & (probes_per_tile - 1):
            # The Triton reduction expects power-of-two probe counts and
            # nonempty groups after excluding either endpoint of a swap.
            from fit_modules import local_scores

            gains = []
            for t in range(len(r)):
                rm = r[t].repeat_interleave(na)
                ad = a[t].repeat(nr)
                values, _ = local_scores(
                    rp[0, t], beta[0, t], lm[t], center[t].double(), mask[t], rm, ad, 1.0
                )
                gains.append(values.reshape(nr, na))
            gain = torch.stack(gains)
        else:
            gain = grouped_action_scores(rp[0], beta[0], lm, center, mask, r, a)
        scores.append(gain.flatten(1))
        removes.append(r[:, :, None].expand_as(gain).flatten(1))
        adds.append(a[:, None, :].expand_as(gain).flatten(1))
    if not scores:
        return ids
    gain, r, a = (torch.cat(parts, dim=1) for parts in (scores, removes, adds))
    val, j = gain.max(1, keepdim=True)
    trial = mask.scatter(1, r.gather(1, j), False).scatter(1, a.gather(1, j), True)
    reader = torch.where(val > 0, trial, mask)
    args = (risk[None], mask[None], reader[None], own[None], layer, int(step))
    kw = dict(
        anchor_pages=anchor,
        current_pages=current,
        last_layer=rt.depth - 1,
        special_heads=tuple(0 if head == h else -1 for h in rt.special_heads),
    )
    if rt.candidate_observer is not None:
        rr, aa, legal, features = proposals(*args, **kw)
        matches = (r[:, :, None] == rr[0, :, None, :]) & (
            a[:, :, None] == aa[0, :, None, :]
        )
        values = (gain[:, :, None] * matches).sum(1).float()
        rt.candidate_observer(features, values, legal, layer, head, int(step))
    chosen = rt.scorer.route(*args, **kw)[0]
    # The reference keeps risk order on unchanged rows, page order on changed rows.
    sorted_ids = (~chosen).int().argsort(dim=1, stable=True)[:, : ids.size(1)]
    return torch.where((chosen != mask).any(1, keepdim=True), sorted_ids, ids)
