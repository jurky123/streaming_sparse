"""Target-only fitting of natural-page summaries, Risk, AdaptivePhi and LocalReader."""

import argparse
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_experiments.review_v1.calibration import fit_theta
from local_experiments.e27_adaptive_query.core import AdaptivePhi
from local_experiments.e29_local_reader.core import LocalReader
from local_experiments.e30_beta_diagnostics.run import local_scores
from local_experiments.full_coverage.train_full_pset import set_loss
from paging import PageLayout
from summary import build, page_terms, risk_features


class LearnedSummary(nn.Module):
    def __init__(self, bank, basis):
        super().__init__()
        h = bank.size(0)
        self.bank = nn.Parameter(bank.transpose(1, 2).contiguous())
        self.group_v = nn.Parameter(bank.clone())
        self.group_gate = nn.Parameter(bank.new_full((h, 32), 0.1))
        self.basis = nn.Parameter(basis.clone())
        self.pool_k = nn.Parameter(bank.new_zeros(h, 4, 128))
        self.pool_v = nn.Parameter(bank.new_zeros(h, 4, 128))
        self.pool_feature = nn.Parameter(bank.new_zeros(h, 4, 32))

    def subset(self, head):
        from types import SimpleNamespace

        return SimpleNamespace(
            **{k: v[head : head + 1] for k, v in self.named_parameters()}
        )


def head_data(record, head, frame):
    q = record["q"][0, :, head].cuda().float()
    rows = (
        torch.linspace(0, len(q) - 1, min(16, len(q)), device=q.device).round().long()
    )
    q = q[rows, None].transpose(0, 1)
    current = record["current_tokens"]
    layout = PageLayout(frame, record["k"].size(1) - frame - current, current)

    def pack(key):
        pages, valid = layout.pack(record[key][:, :, head : head + 1].cuda())
        return pages.squeeze(3), valid

    k, valid = pack("k")
    v, _ = pack("v")
    return layout, q, k, v, valid, record["dense"][0, rows.cpu(), head].cuda().float()


def selected_mask(layout, risk, query_start, share=0.42, budget_fraction=0.10):
    a, h, c = layout.pages
    nh, nc = layout.slots(budget_fraction, share)
    own = a + h + query_start // 64
    m = torch.zeros_like(risk, dtype=torch.bool)
    m[:a] = True
    m[a : a + h][risk[a : a + h].argsort(descending=True, stable=True)[:nh]] = True
    scores = risk[a + h :].clone()
    scores[own - a - h] = torch.inf
    m[a + h :][scores.argsort(descending=True, stable=True)[:nc]] = True
    return m, own


def candidates(risk, mask, own, layout):
    a, h, c = layout.pages
    ids = torch.arange(len(risk), device=risk.device)
    pairs = []
    for start, end in ((a, a + h), (a + h, a + h + c)):
        region = (ids >= start) & (ids < end)
        rm = ids[region & mask & (ids != own)]
        ad = ids[region & ~mask]
        rm = rm[risk[rm].argsort(stable=True)[:8]]
        ad = ad[risk[ad].argsort(descending=True, stable=True)[:16]]
        pairs.append(torch.cartesian_prod(rm, ad))
    return torch.cat(pairs).T


def fit_layer(layer, paths, bases, frame, phi, reader, read_opt, folder):
    dirs = torch.load(bases / f"layer{layer}.pt", weights_only=True)
    model = LearnedSummary(dirs["key"]["basis"], dirs["value"]["basis"]).cuda()
    proj = dirs["output"]["basis"].cuda()
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    heads = model.bank.size(0)
    theta = torch.ones(heads, 4, device="cuda")
    for phase in ("summary", "risk", "reader"):
        stored = [[] for _ in range(heads)]
        for path in paths:
            row = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            if phase == "summary":
                optim.zero_grad()
            for head in range(heads):
                m = model.subset(head)
                layout, q, k, v, valid, dense = head_data(row, head, frame)
                with torch.set_grad_enabled(phase == "summary"):
                    s, n = build(m, k, v, valid, layout.pages[-1])
                    lz, ex, ls, ap = page_terms(q, k, v, valid, s, n, m.basis)
                    feat = risk_features(q, s, n)
                    risk = (feat[0].detach() @ theta[head]).mean(0)
                    mask, own = selected_mask(layout, risk, row["query_start"])
                    pred = (
                        torch.where(mask, lz, ls).softmax(-1)[..., None]
                        * torch.where(mask[:, None], ex, ap)
                    ).sum(2)
                if phase == "summary":
                    loss = (
                        pred - dense
                    ).square().mean() / dense.square().mean().clamp_min(1e-8)
                    (loss / heads).backward()
                elif phase == "risk":
                    lm = lz.logsumexp(-1, keepdim=True)
                    residual = (lz - lm).exp()[..., None] * (
                        ex - dense[None, :, None]
                    ) - (ls - lm).exp()[..., None] * (ap - dense[None, :, None])
                    stored[head].append(
                        (
                            feat.flatten(0, 2).cpu(),
                            residual.norm(dim=-1).flatten().cpu(),
                        )
                    )
                else:
                    logits = ls[0].double().log_softmax(-1)
                    target_r = (ex - ap)[0] @ proj[head]
                    beta = (lz - ls)[0]
                    center = (
                        ap[0] - (logits.exp()[..., None] * ap[0]).sum(1, keepdim=True)
                    ).float() @ proj[head]
                    rp, bp = reader(s, phi(q[0], s))
                    loss = F.smooth_l1_loss(rp, target_r) + F.smooth_l1_loss(bp, beta)
                    rm, ad = candidates(risk, mask, own, layout)
                    if len(rm):
                        norm = dense.square().sum() / len(dense) + 1e-12
                        gains, _ = local_scores(
                            rp, bp, logits, center.double(), mask, rm, ad, norm
                        )
                        # True gains use the full D-dimensional values in the same mixed output.
                        gt, _ = local_scores(
                            (ex - ap)[0],
                            beta,
                            logits,
                            ap[0].double(),
                            mask,
                            rm,
                            ad,
                            norm,
                        )
                        loss = loss + set_loss(
                            gains, gt, gt.square().mean().sqrt().clamp_min(1e-8)
                        )
                    read_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(phi.parameters()) + list(reader.parameters()),
                        1,
                        error_if_nonfinite=True,
                    )
                    read_opt.step()
            if phase == "summary":
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optim.step()
        if phase == "risk":
            for head, items in enumerate(stored):
                x, y = zip(*items)
                theta[head] = fit_theta(torch.cat(x)[None], torch.cat(y)[None])[0][
                    0
                ].cuda()
    torch.save(
        dict(summary=model.cpu().state_dict(), theta=theta.cpu(), B=proj.cpu()),
        folder / f"layer{layer}.pt",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["causvid", "longlive"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    folder = a.root / "modules"
    folder.mkdir(exist_ok=True)
    torch.manual_seed(113)
    phi = AdaptivePhi().cuda()
    reader = LocalReader().cuda()
    opt = torch.optim.Adam([*phi.parameters(), *reader.parameters()], lr=1e-4)
    for layer in range(1, 40 if a.model == "causvid" else 30):
        paths = sorted(a.root.glob(f"*_*/chunk*_step*_layer{layer}.pt"))
        if not paths:
            raise ValueError(f"missing training records for layer {layer}")
        random.Random(113 + layer).shuffle(paths)
        fit_layer(
            layer,
            paths,
            a.root / "bases",
            1560 if a.model == "causvid" else 880,
            phi,
            reader,
            opt,
            folder,
        )
        print("fitted", layer, flush=True)
    torch.save(
        dict(phi=phi.cpu().state_dict(), reader=reader.cpu().state_dict()),
        folder / "reader.pt",
    )


if __name__ == "__main__":
    main()
