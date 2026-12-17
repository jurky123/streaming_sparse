"""Choose quota and swap scope on two independent prompts, then evaluate a third."""

import csv
import torch
from krea_calibrate import GRID, CASES, OUT, FIELDS
from krea_reuse import save


def select():
    torch.set_num_threads(2)
    names = [n for n, _ in CASES if (OUT / f"{n}.pt").exists()]
    samples = [torch.load(OUT / f"{n}.pt", map_location="cpu", weights_only=True) for n in names]
    keys = samples[0]["keys"]
    assert all(s["keys"] == keys and s["fields"] == FIELDS for s in samples)
    data = torch.stack([s["values"] for s in samples]).double()
    totals = data.sum(-1)
    energy = totals[:, :, 0]

    def col(tag):
        return totals[:, :, FIELDS.index(tag)]

    base = col("q20")
    chunk, pos, step, layer = torch.tensor(
        [(c, p, 5 if s == "clean" else int(s), layer_id) for c, p, s, layer_id in keys]
    ).T
    den = step < 5

    def nmse(x, m):
        return (x[:, m].sum(1) / energy[:, m].sum(1)).tolist()

    masks = {
        "all": step >= 0,
        "clean": ~den,
        "denoise": den,
        "early": den & (chunk == 2),
        "full": den & (chunk == 6),
        "roll": den & (chunk == 7),
    }
    masks.update({str(i): step == i for i in range(5)})
    masks.update({f"clean{i}": (~den) & (pos == i) for i in range(1, 6)})
    metrics = {
        name: {tag: nmse(col(tag), mask) for tag in FIELDS[1:]} for name, mask in masks.items()
    }
    print("cases", names)
    for group in ["all", "denoise", "clean", "early", "full", "roll"]:
        print(group, {tag: [round(x, 7) for x in values] for tag, values in metrics[group].items()})
    save(OUT / "metrics.json", dict(names=names, groups=metrics))
    if len(samples) < 2:
        return

    # Preserve the old 15 layer-step cost limit. Select each action only if
    # the same signed improvement holds in both development trajectories.
    def conservative(scores):
        return scores[:2].min().item()

    curves = {}
    for kind in ("early", "full", "clean"):
        actions = {}
        for i in [5] if kind == "clean" else range(5):
            m = step == i
            if kind == "early":
                m = m & (chunk == 2)
            elif kind == "full":
                m = m & (chunk >= 6)
            gain = {
                q: conservative(1 - col(f"q{q}")[:, m].sum(1) / base[:, m].sum(1)) for q in GRID
            }
            actions[i] = max(gain, key=gain.get)
        curves[kind] = actions
    scopes = {}
    for tag in ("swap", "reader"):
        scores = []
        for s in range(5):
            for layer_id in range(1, 40):
                m = (step == s) & (layer == layer_id)
                gain = (base[:, m] - col(tag)[:, m]).sum(1) / base[:, den].sum(1)
                scores.append((conservative(gain), s, layer_id, gain.tolist()))
        ranked = sorted(scores, reverse=True)
        scopes[tag] = {
            s: sorted([layer_id for g, t, layer_id, _ in ranked if g > 0 and t == s][:3])
            for s in range(5)
        }
        with (OUT / f"{tag}_layer_steps.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["step", "layer", *names])
            for _, s, layer_id, values in ranked:
                w.writerow([s, layer_id, *values])
    fixed = {s: [7, 19, 31] for s in range(5)}

    def selected(scope, tag):
        use = torch.tensor(
            [s != "clean" and layer_id in scope[int(s)] for _, _, s, layer_id in keys]
        )
        return torch.where(use[None], col(tag), base)

    choices = {
        "off": base,
        "original": selected(fixed, "swap"),
        "reader_same": selected(fixed, "reader"),
        "swap_selected": selected(scopes["swap"], "swap"),
        "reader_selected": selected(scopes["reader"], "reader"),
    }
    gains = {
        name: (1 - x[:, den].sum(1) / base[:, den].sum(1)).tolist() for name, x in choices.items()
    }
    best = max(("off", "swap_selected", "reader_selected"), key=lambda t: min(gains[t][:2]))
    combined = base.clone()
    for j, (c, p, s, layer_id) in enumerate(keys):
        kind = "clean" if s == "clean" else "early" if c == 2 else "full"
        combined[:, j] = col(f"q{curves[kind][int(step[j])]}")[:, j]
    plan = dict(grid=curves, scopes=scopes, best=best)
    print(plan)
    save(OUT / "plan.json", plan)
    report = dict(names=names, quota_nmse=nmse(combined, masks["all"]), denoise_sse_reduction=gains)
    print(report)
    save(OUT / "local.json", report)
    # Rank heads for diagnosis only. Do not select a head on the test trajectory.
    with (OUT / "heads.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["policy", "layer", "step", "head", *names])
        for tag in ("swap", "reader"):
            delta = data[:, :, FIELDS.index("q20")] - data[:, :, FIELDS.index(tag)]
            for s in range(5):
                for layer_id in range(1, 40):
                    vals = delta[:, (step == s) & (layer == layer_id)].sum(1).T.tolist()
                    w.writerows([[tag, layer_id, s, h, *v] for h, v in enumerate(vals)])


if __name__ == "__main__":
    select()
