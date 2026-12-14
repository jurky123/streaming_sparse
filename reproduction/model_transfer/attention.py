"""BF16 correctness path for independently calibrated, cached-window target models."""

import os
from pathlib import Path

import torch

from fit_modules import (
    LearnedSummary,
    AdaptivePhi,
    LocalReader,
    candidates,
    local_scores,
)
from local_experiments.review_v1.ops import Summary, haar
from local_experiments.video_runtime_v1.page import encode, read
from profiling.module_ablation.latent_policy.pair import Swap as Swap, proposals
from paging import PageLayout
from summary import build, risk_features


class TargetAttention:
    def __init__(self, folder, frame, depth):
        folder = Path(folder)
        self.budget_fraction = 0.10
        self.current_share = 0.42
        self.frame = frame
        self.depth = depth
        self.parameters = {}
        for layer in range(1, depth):
            rec = torch.load(
                folder / f"layer{layer}.pt", map_location="cuda", weights_only=True
            )
            state = rec["summary"]
            m = LearnedSummary(state["bank"].transpose(1, 2), state["basis"])
            m.load_state_dict(state)
            self.parameters[layer] = (m.eval(), rec["theta"], rec["B"])
        rec = torch.load(folder / "reader.pt", map_location="cuda", weights_only=True)
        self.reader = LocalReader().cuda().eval()
        self.reader.load_state_dict(rec["reader"])
        self.phi = AdaptivePhi().cuda().eval()
        self.phi.load_state_dict(rec["phi"])
        self.scorer = None
        self.candidate_observer = None
        self.layers = set()
        self.special_heads = (-1, -1)
        self.record = None
        sm80 = torch.cuda.get_device_capability() == (8, 0)
        accepted = "1" if sm80 else "0"
        self.batched_correction = (
            os.getenv("TRANSFER_BATCHED_CORRECTION", accepted) == "1"
        )
        self.multihead = os.getenv("TRANSFER_MULTIHEAD", "0") == "1"
        self.batch_reader_policy = os.getenv("TRANSFER_BATCH_READER_POLICY", "0") == "1"
        self.shared_reader = os.getenv("TRANSFER_SHARED_READER", "1") == "1"
        self.compact_reader = os.getenv("TRANSFER_COMPACT_READER", "1") == "1"
        self.packed_sm80 = os.getenv("TRANSFER_PACKED_SM80", "1") == "1" and sm80
        self.force = None
        self.history = {}
        self.reuse_history = False
        self.cache_packed_history = os.getenv("TRANSFER_CACHE_PACKED", "0") == "1"
        self.own_scale = os.getenv("TRANSFER_OWN_SCALE", "0") == "1"
        self.fused_risk = os.getenv("TRANSFER_FUSED_RISK", "0") == "1"
        self.page_packs = {}
        use_graph = os.getenv("TRANSFER_BASE_GRAPH")
        if use_graph is None:
            use_graph = "1" if "A100" in torch.cuda.get_device_name() else "0"
        from functools import partial

        self.mixed_workspace = None
        if os.getenv("TRANSFER_MIXED_KERNEL", accepted) == "1":
            from local_experiments.video_runtime_v1.attention import Workspace

            self.mixed_workspace = Workspace()
        self.base_attention = (
            GraphBaseTiles(self.mixed_workspace)
            if use_graph == "1"
            else partial(base_tiles, mixed_workspace=self.mixed_workspace)
        )

    def reset(self):
        self._correction_graph = None
        self._encoded_pages = {}
        self.history.clear()
        self.page_packs.clear()

    @torch.no_grad()
    def __call__(self, q, k, v, layer, chunk, step):
        m, theta, B = self.parameters[layer]
        nk, nq = k.size(1), q.size(1)
        layout = PageLayout(self.frame, nk - self.frame - nq, nq)
        if (
            self.multihead
            and self.mixed_workspace is not None
            and self.force is None
            and q.size(2) == m.bank.size(0)
            and (
                layer not in self.layers
                or step == "clean"
                or (self.batched_correction and self.scorer is not None)
            )
        ):
            from multihead import attention

            return attention(self, q, k, v, layer, chunk, step, layout)
        anchor, history, current = layout.pages
        split = anchor + history
        pk, valid = layout.pack(k)
        pv, _ = layout.pack(v)
        pk = pk[0].permute(2, 0, 1, 3)
        pv = pv[0].permute(2, 0, 1, 3)
        qh = q[0].transpose(0, 1)
        corrected = layer in self.layers and step != "clean"
        output = torch.empty_like(qh)
        for h in range(qh.size(0)):
            model = m.subset(h)
            key = (layer, h)
            if self.history.get(key, (None,))[0] != chunk:
                hist, hcount = build(
                    model,
                    pk[h : h + 1, :split],
                    pv[h : h + 1, :split],
                    valid[:split],
                    0,
                )
                self.history[key] = (chunk, hist, hcount)
            _, hist, hcount = self.history[key]
            cur, ccount = build(
                model,
                pk[h : h + 1, split:],
                pv[h : h + 1, split:],
                valid[split:],
                current,
            )
            s = Summary(
                *(
                    torch.cat((getattr(hist, f), getattr(cur, f)), 1)
                    for f in ("keys", "mean", "detail", "stats")
                )
            )
            n = torch.cat((hcount, ccount))
            rep = s.mean.float()[:, :, None] + torch.einsum(
                "ar,hpak,hdk->hprd",
                haar(q),
                s.detail.float(),
                model.basis.bfloat16().float(),
            )
            active = corrected and (self.force is None or h == self.force[0])
            if not active:
                output[h] = self.base_attention(
                    qh[h : h + 1],
                    pk[h],
                    pv[h],
                    valid,
                    s,
                    n,
                    rep,
                    theta[h],
                    layout,
                    share=self.current_share,
                    budget_fraction=self.budget_fraction,
                )
                continue
            if corrected:
                co, A, _ = encode(s, self.reader, self.phi, B[h : h + 1].double())
            if (
                self.batched_correction
                and self.force is None
                and self.scorer is not None
            ):
                from batched_correction import route

                projected = rep[0] @ B[h]

                def correct(probes, risk, ids, pos):
                    return route(
                        self,
                        probes,
                        risk,
                        ids,
                        pos,
                        s,
                        n,
                        projected,
                        (co, A),
                        layout,
                        layer,
                        h,
                        step,
                    )

                output[h] = base_tiles(
                    qh[h : h + 1],
                    pk[h],
                    pv[h],
                    valid,
                    s,
                    n,
                    rep,
                    theta[h],
                    layout,
                    share=self.current_share,
                    budget_fraction=self.budget_fraction,
                    correct=correct,
                    mixed_workspace=self.mixed_workspace,
                )
                continue
            changed = {}
            for t in [self.force[1]] if self.force is not None else range(current):
                tile = qh[h : h + 1, 64 * t : 64 * (t + 1)]
                probes = tile[
                    :,
                    torch.linspace(
                        0, tile.size(1) - 1, min(16, tile.size(1)), device=q.device
                    )
                    .round()
                    .long(),
                ]
                risk = (risk_features(probes, s, n)[0] @ theta[h]).mean(0)
                from fit_modules import selected_mask

                mask, own = selected_mask(
                    layout, risk, 64 * t, self.current_share, self.budget_fraction
                )
                initial = mask.clone()
                if corrected:
                    rp, beta = read(probes[:, None], co, A, self.phi)
                    logits = (
                        probes.float() @ s.keys[0].float().flatten(0, 1).T / 128**0.5
                    )
                    logits = logits.view(probes.size(1), -1, 4) + n.float().log()
                    lm = logits.logsumexp(-1)
                    center = logits.softmax(-1).unsqueeze(-2) @ (
                        (rep[0] @ B[h]).unsqueeze(0)
                    )
                    rm, ad = candidates(risk, mask, own, layout)
                    reader_mask = mask.clone()
                    if rm.numel():
                        gain, _ = local_scores(
                            rp[0, 0],
                            beta[0, 0],
                            lm,
                            center.squeeze(-2).double(),
                            mask,
                            rm,
                            ad,
                            1.0,
                        )
                        j = gain.argmax()
                        if gain[j] > 0:
                            reader_mask[rm[j]] = False
                            reader_mask[ad[j]] = True
                    # Local head index is zero in this reference implementation.
                    kw = dict(
                        anchor_pages=anchor,
                        current_pages=current,
                        last_layer=self.depth - 1,
                        special_heads=tuple(
                            0 if h == i else -1 for i in self.special_heads
                        ),
                    )
                    args = (
                        risk[None, None],
                        mask[None, None],
                        reader_mask[None, None],
                        torch.tensor([[own]], device=q.device),
                        layer,
                        int(step),
                    )
                    if self.candidate_observer is not None:
                        # Keep the Reader's continuous prediction for each legal action.
                        removes, adds, legal, features = proposals(*args, **kw)
                        values = risk.new_zeros(3)
                        if rm.numel():
                            match = (rm[:, None] == removes.flatten()) & (
                                ad[:, None] == adds.flatten()
                            )
                            values = (gain[:, None] * match).sum(0).float()
                        self.candidate_observer(
                            features, values, legal, layer, h, int(step)
                        )
                    if self.force is not None and self.force[:2] == (h, t):
                        rm, ad, ok, f = proposals(*args, **kw)
                        self.record = (f[0, 0].tolist(), ok[0, 0].tolist())
                        j = self.force[2]
                        if j is not None and ok[0, 0, j]:
                            mask[rm[0, 0, j]] = False
                            mask[ad[0, 0, j]] = True
                    elif self.scorer is not None:
                        mask = self.scorer.route(*args, **kw)[0, 0]
                if not torch.equal(initial, mask):
                    changed[t] = mask
            output[h] = base_tiles(
                qh[h : h + 1],
                pk[h],
                pv[h],
                valid,
                s,
                n,
                rep,
                theta[h],
                layout,
                changed,
                mixed_workspace=self.mixed_workspace,
                share=self.current_share,
                budget_fraction=self.budget_fraction,
            )
        return output.transpose(0, 1)[None]


def base_tiles(
    qh,
    pk,
    pv,
    valid,
    s,
    n,
    rep,
    theta,
    layout,
    changed=None,
    share=0.42,
    budget_fraction=0.10,
    correct=None,
    mixed_workspace=None,
):
    """Batched reference path for uncorrected layers. Group query tiles to bound memory."""
    anchor, hist, current = layout.pages
    nh, nc = layout.slots(budget_fraction, share)
    pad = 64 * current - qh.size(1)
    query = torch.nn.functional.pad(qh, (0, 0, 0, pad)).reshape(current, 64, 128)
    output = []
    for first in range(0, current, 8):
        qq = query[first : first + 8]
        tiles = len(qq)
        pos = torch.arange(first, first + tiles, device=qq.device)
        length = (qh.size(1) - pos * 64).clamp_max(64)
        # Identical M16 probes on full tiles; on tails retain only real probes.
        count = length.clamp_max(16)
        i = torch.arange(16, device=qq.device)[None]
        rows = (
            (i * (length[:, None] - 1) / (count[:, None] - 1).clamp_min(1))
            .round()
            .long()
            .clamp(0, 63)
        )
        probes = qq.gather(1, rows[:, :, None].expand(-1, -1, 128))
        features = risk_features(probes.reshape(1, -1, 128), s, n)[0].reshape(
            tiles, 16, -1, 4
        )
        risk = ((features @ theta) * (i < count[:, None])[..., None]).sum(1) / count[
            :, None
        ]
        hr = (
            risk[:, anchor : anchor + hist].argsort(descending=True, stable=True)[
                :, :nh
            ]
            + anchor
        )
        cr = (
            risk[:, -current:]
            .scatter(1, pos[:, None], torch.inf)
            .argsort(descending=True, stable=True)[:, :nc]
            + anchor
            + hist
        )
        ids = torch.cat(
            (torch.arange(anchor, device=qq.device).expand(tiles, -1), hr, cr), 1
        )
        if correct is not None:
            tail = qh.size(1) % 64
            if tail and tail < 16 and first + tiles == current:
                parts = []
                if tiles > 1:
                    parts.append(correct(probes[:-1], risk[:-1], ids[:-1], pos[:-1]))
                parts.append(correct(probes[-1:, :tail], risk[-1:], ids[-1:], pos[-1:]))
                ids = torch.cat(parts)
            else:
                ids = correct(probes, risk, ids, pos)
        if changed:
            for t, mask in changed.items():
                if first <= t < first + tiles:
                    ids[t - first] = mask.nonzero().flatten()
        if mixed_workspace is not None:
            output.append(ids)
            continue
        rk, rv = pk[ids].flatten(1, 2), pv[ids].flatten(1, 2)
        exact = (qq.float() @ rk.float().transpose(1, 2)) / 128**0.5
        exact = exact.masked_fill(~valid[ids].flatten(1, 2)[:, None], -torch.inf)
        z = qq.float() @ s.keys[0].flatten(0, 1).float().T / 128**0.5
        z = z.view(tiles, 64, -1, 4) + n.float().log()
        z = z.scatter(
            2, ids[:, None, :, None].expand(-1, 64, -1, 4), -torch.inf
        ).flatten(2)
        probs = torch.cat((exact, z), -1).softmax(-1)
        width = rk.size(1)
        output.append(
            probs[:, :, :width] @ rv.float()
            + probs[:, :, width:] @ rep[0].flatten(0, 1)
        )
    if mixed_workspace is not None:
        from local_experiments.video_runtime_v1.stream_attention import mixed_attention

        ids = torch.cat(output)[None]
        mask = torch.zeros(
            1, current, valid.size(0), device=ids.device, dtype=torch.bool
        ).scatter_(2, ids, True)

        def native(x):
            return x.reshape(1, -1, 1, 128).contiguous()

        result = mixed_attention(
            native(query),
            native(pk),
            native(pv),
            s,
            rep.contiguous(),
            ids,
            mask,
            mixed_workspace,
            valid=valid.contiguous(),
            sizes=n.contiguous(),
        )
        return result.reshape(-1, 128)[: qh.size(1)]
    return torch.cat(output, 0).reshape(-1, 128)[: qh.size(1)]


class GraphBaseTiles:
    """Reuse the single-head base attention launches across heads and layers."""

    def __init__(self, mixed_workspace=None):
        self.mixed_workspace = mixed_workspace
        self.signature = None

    def __call__(
        self, q, k, v, valid, summary, n, rep, theta, layout, *, share, budget_fraction
    ):
        fields = (summary.keys, summary.mean, summary.detail, summary.stats)
        inputs = (q, k, v, valid, *fields, n, rep, theta)
        signature = (
            q.device,
            layout,
            share,
            budget_fraction,
            tuple((x.shape, x.dtype, x.stride()) for x in inputs),
        )
        if self.signature != signature:
            self.graph = None
            self.buffers = [x.clone() for x in inputs]
            q0, k0, v0, mask, keys, mean, detail, stats, n0, rep0, theta0 = self.buffers
            args = (
                q0,
                k0,
                v0,
                mask,
                Summary(keys, mean, detail, stats),
                n0,
                rep0,
                theta0,
                layout,
            )
            kwargs = dict(
                share=share,
                budget_fraction=budget_fraction,
                mixed_workspace=self.mixed_workspace,
            )
            stream = torch.cuda.Stream(device=q.device)
            stream.wait_stream(torch.cuda.current_stream(q.device))
            with torch.cuda.stream(stream):
                base_tiles(*args, **kwargs)
            torch.cuda.current_stream(q.device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = base_tiles(*args, **kwargs)
            self.signature = signature
        else:
            for buffer, value in zip(self.buffers, inputs):
                buffer.copy_(value)
        self.graph.replay()
        return self.output
