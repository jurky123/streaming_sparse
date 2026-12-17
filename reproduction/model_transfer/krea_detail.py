"""Exploratory splits with the same two development cases. No new inference."""

import json
import torch
from krea_calibrate import OUT, GRID, CASES
from krea_reuse import save


def detail():
    items = [
        torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True) for name, _ in CASES
    ]
    row = items[0]
    fields = row["fields"]
    data = torch.stack([item["values"] for item in items]).double()

    def value(key):
        return data[:, :, fields.index(key)]

    base = value("q20")
    step, pos, layer = torch.tensor(
        [(int(s) if s != "clean" else 5, p, idx) for _, p, s, idx in row["keys"]]
    ).T
    clean = step == 5

    def total(x):
        return x.sum((1, 2))

    by_position = {}
    mixed = base.clone()
    for p in range(1, 6):
        sel = clean & (pos == p)
        gain = {q: 1 - total(value(f"q{q}")[:, sel]) / total(base[:, sel]) for q in GRID}
        best = max(gain, key=lambda q: float(gain[q][:2].min()))
        by_position[p] = dict(quota=best, gain=gain[best].tolist())
        mixed[:, sel] = value(f"q{best}")[:, sel]
    plan = json.loads((OUT / "plan.json").read_text())
    heads = {}
    for key in ["reader", "swap"]:
        delta = base - value(key)
        selected = []
        fixed = torch.zeros_like(delta)
        for s, layers in plan["scopes"][key].items():
            for idx in layers:
                m = (step == int(s)) & (layer == idx)
                keep = delta[:2, m].sum(1).amin(0) > 0
                fixed[:, m] = delta[:, m] * keep
                selected.append(
                    dict(step=int(s), layer=idx, heads=keep.nonzero().flatten().tolist())
                )
        heads[key] = dict(
            selection=selected,
            n=sum(len(t["heads"]) for t in selected),
            reduction=(total(fixed) / total(base[:, ~clean])).tolist(),
        )
    result = dict(
        clean=by_position,
        clean_sse_drop=(1 - total(mixed[:, clean]) / total(base[:, clean])).tolist(),
        heads=heads,
    )
    save(OUT / "detail.json", result)
    print(by_position, result["clean_sse_drop"])
    for key in heads:
        print(key, heads[key]["n"], heads[key]["reduction"])


if __name__ == "__main__":
    detail()
