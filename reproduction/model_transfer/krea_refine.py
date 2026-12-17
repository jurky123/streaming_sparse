"""Krea 18+3 quality experiment. New checkpoints only, no benchmark input in fitting."""

import json
import torch
from krea_calibrate import k, setup, OUT
from krea_reuse import RUN, save

ROOT = RUN / "refine_v3"
TRAIN = [("city_walk", 722), ("bird_flight", 919)]
SHARE = 20 / 49
PLAN = json.loads((OUT / "plan.json").read_text())


def pick(layout, risk, tile):
    anchor, history, _ = layout.pages
    nh, nc = layout.slots(0.1, SHARE)
    last = anchor + history
    mask = torch.zeros_like(risk, dtype=torch.bool)
    mask[:, :anchor] = True
    mask[:, anchor:last].scatter_(
        1, risk[:, anchor:last].argsort(dim=1, descending=True, stable=True)[:, :nh], True
    )
    now = risk[:, last:].clone()
    now[:, tile] = torch.inf
    mask[:, last:].scatter_(1, now.argsort(dim=1, descending=True, stable=True)[:, :nc], True)
    return mask, last + tile


def train(runner, rt):
    from fit_modules import candidates, local_scores, set_loss
    from summary import build, page_terms, risk_features, Summary
    from paging import PageLayout
    import torch.nn.functional as F

    folder = ROOT / "modules"
    folder.mkdir(exist_ok=True)
    torch.manual_seed(721)
    opt = {
        i: torch.optim.Adam(m.parameters(), lr=0.00022) for i, (m, _, _) in rt.parameters.items()
    }
    pars = list(rt.reader.parameters()) + list(rt.phi.parameters())
    reader_opt = torch.optim.Adam(pars, lr=0.000015)
    moments = {i: torch.zeros(40, 5, 5, device="cuda", dtype=torch.float64) for i in opt}
    counts = {i: 0 for i in opt}
    rcount = 0

    def update(query, key, val, layer, chunk, step, pos):
        nonlocal rcount
        y = k.dense(query, key, val)
        if layer == 0 or chunk not in (2, 6, 7):
            return y
        clean = step == "clean"
        if clean and (pos == 0 or (pos != 1 and pos != min(chunk, 6) - 1)):
            return y
        if not clean and int(step) not in (
            (layer + example + chunk) % 5,
            (layer + example + chunk + 2) % 5,
        ):
            return y
        with torch.inference_mode(False), torch.enable_grad():
            m, t, b = rt.parameters[layer]
            layout = PageLayout(k.FRAME, key.shape[1] - k.BLOCK - k.FRAME, k.BLOCK)
            tile = (layer * 13 + example * 17 + chunk * 5 + counts[layer] * 11) % 73
            rows = tile * 64 + torch.linspace(0, 63, 16, device="cuda").round().long()
            q = query[0, rows].transpose(0, 1).float().contiguous()
            ref = y[0, rows].transpose(0, 1).float().contiguous()

            def pack(x):
                p, valid = layout.pack(x)
                return p[0].permute(2, 0, 1, 3).contiguous(), valid

            pk, valid = pack(key)
            pv, _ = pack(val)
            opt[layer].zero_grad(set_to_none=True)
            s, n = build(m, pk, pv, valid, layout.pages[-1])
            lz, ex, ls, ap = page_terms(q, pk, pv, valid, s, n, m.basis)
            with torch.no_grad():
                feat = risk_features(q, s, n)
                risk = (feat * t[:, None, None, :]).sum(-1).mean(1)
                mask, own = pick(layout, risk, tile)
                norm = lz.logsumexp(-1, keepdim=True)
                residual = (lz - norm).exp()[..., None] * (ex - ref[:, :, None]) - (
                    ls - norm
                ).exp()[..., None] * (ap - ref[:, :, None])
                # Equal contribution per training event, exclude always-exact anchor.
                a = layout.pages[0]
                x = (
                    torch.cat([feat, residual.norm(dim=-1, keepdim=True)], -1)[:, :, a:]
                    .flatten(1, 2)
                    .double()
                )
                x = x / x[:, :, -1:].square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
                moments[layer].add_(x.transpose(1, 2) @ x / x.shape[1])
            pred = (
                torch.where(mask[:, None], lz, ls).softmax(-1)[..., None]
                * torch.where(mask[:, None, :, None], ex, ap)
            ).sum(2)
            loss = (
                (pred - ref).square().mean((1, 2)) / ref.square().mean((1, 2)).clamp_min(1e-6)
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt[layer].step()
            counts[layer] += 1
            if not clean and layer in (8, 9, 10, 11, 12, 13):
                for h in [
                    (layer + counts[layer] * 7 + example * 13 + j * 19) % 40 for j in range(2)
                ]:
                    sub = Summary(
                        *(getattr(s, f)[h : h + 1].detach() for f in Summary.__dataclass_fields__)
                    )
                    rp, bp = rt.reader(sub, rt.phi(q[h], sub))
                    target = (ex[h] - ap[h]).detach()
                    beta = (lz[h] - ls[h]).detach()
                    logits = ls[h].detach().double().log_softmax(-1)
                    approx = ap[h].detach().double()
                    center = (approx - (logits.exp()[..., None] * approx).sum(1, keepdim=True)) @ b[
                        h
                    ].double()
                    rm, ad = candidates(risk[h], mask[h], own, layout)
                    den = ref[h].square().sum() / len(ref[h]) + 1e-12
                    gains, _ = local_scores(rp, bp, logits, center, mask[h], rm, ad, den)
                    gt, _ = local_scores(target, beta, logits, approx, mask[h], rm, ad, den)
                    rloss = (
                        F.smooth_l1_loss(rp, target @ b[h])
                        + F.smooth_l1_loss(bp, beta)
                        + set_loss(gains, gt, gt.square().mean().sqrt().clamp_min(1e-8))
                    )
                    reader_opt.zero_grad(set_to_none=True)
                    rloss.backward()
                    torch.nn.utils.clip_grad_norm_(pars, 1, error_if_nonfinite=True)
                    reader_opt.step()
                    rcount += 1
        return y

    original = runner.predict

    def teacher(x, step, position=None):
        out = original(x, step, position)
        if runner.chunk == 6 and step != "clean":
            refs[int(step)] = out.cpu()
        return out

    runner.predict = teacher
    runner.baseline = update
    for example, (scene, seed) in enumerate(TRAIN):
        refs = {}
        z = runner.run(scene, seed, 8, mode="exact")
        prior = torch.load(OUT / (scene + ".pt"), weights_only=True, map_location="cpu")
        assert torch.equal(z, prior["latents"]) and len(refs) == 5
        torch.save(refs, ROOT / (scene + "_x0.pt"))
        print("fit", scene, counts[1], rcount)
    runner.baseline = None
    runner.predict = original
    for layer, (m, t, b) in rt.parameters.items():
        # Nonnegative ridge via projected coordinate descent on scaled features.
        cov = moments[layer] / counts[layer]
        scale = cov.diagonal(dim1=1, dim2=2).sqrt().clamp_min(1e-9)
        cov = cov / scale[:, :, None] / scale[:, None, :]
        gram = cov[:, :4, :4] + 0.025 * torch.eye(4, device="cuda")
        target = cov[:, :4, 4]
        w = torch.zeros_like(target)
        for _ in range(32):
            for j in range(4):
                w[:, j] = (
                    w[:, j] + (target[:, j] - (gram[:, j] * w).sum(-1)) / gram[:, j, j]
                ).clamp_min(0)
        theta = (w / scale[:, :4] * scale[:, 4:]).float()
        stable = theta.sum(-1) > 1e-10
        theta = torch.where(stable[:, None], theta, t)
        assert torch.isfinite(theta).all()
        torch.save(
            dict(
                summary={key: v.cpu() for key, v in m.state_dict().items()},
                theta=theta.cpu(),
                B=b.cpu(),
            ),
            folder / f"layer{layer}.pt",
        )
    torch.save(
        {
            key: {n: v.cpu() for n, v in model.state_dict().items()}
            for key, model in [("reader", rt.reader), ("phi", rt.phi)]
        },
        folder / "reader.pt",
    )
    save(
        ROOT / "training.json",
        dict(cases=TRAIN, per_layer=counts, reader_updates=rcount, share=SHARE),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    train(*setup())
