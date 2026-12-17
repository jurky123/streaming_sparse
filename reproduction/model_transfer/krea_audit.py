"""CPU checks of the weights actually consumed by Krea, no checkpoint edits."""

import json
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from fit_modules import AdaptivePhi, LocalReader, LearnedSummary
from step_fit import fit
from krea_reuse import RUN, save


def audit():
    rows = json.loads((RUN / "replays.json").read_text())
    policy = json.loads((RUN / "policy.json").read_text())
    exact = fit([RUN / "replays.json"], 5)
    exact["layers"] = policy["layers"]
    assert policy == exact
    fit_path = RUN / "modules"

    def load(p):
        return torch.load(p, weights_only=True, map_location="cpu")

    records = []
    theta = []
    for layer in range(1, 40):
        weights = load(fit_path / f"layer{layer}.pt")
        base = load(RUN / f"bases/layer{layer}.pt")
        init = LearnedSummary(base["key"]["basis"], base["value"]["basis"])
        assert torch.equal(base["output"]["basis"], weights["B"])
        assert all(
            torch.isfinite(t).all()
            for t in [weights["theta"], weights["B"], *weights["summary"].values()]
        )
        theta.append(weights["theta"])
        records.append(
            {
                n: int((weights["summary"][n] != x).flatten(1).any(1).sum())
                for n, x in init.state_dict().items()
            }
        )
        files = sorted((RUN / "records").glob(f"step*_layer{layer}.pt"))
        assert len(files) == 2
    t = torch.cat(theta)
    torch.manual_seed(113)
    phi, reader = AdaptivePhi(), LocalReader()
    r = load(fit_path / "reader.pt")
    checks = {}
    for key, module in [("phi", phi), ("reader", reader)]:
        init = module.state_dict()
        assert all(torch.isfinite(x).all() for x in r[key].values())
        checks[key] = dict(
            changed=sum(not torch.equal(x, init[n]) for n, x in r[key].items()), tensors=len(init)
        )
        module.load_state_dict(r[key], strict=True)

    def score(data, spec):
        grouped = {}
        for row in data:
            f = row["feature"][:-2] + [int(row["head"] == h) for h in spec["special_heads"]]
            mu, sd, w = map(np.asarray, spec["steps"][row["step"]])
            pred = ((f - mu) / sd) @ w[:-1] + w[-1]
            grouped.setdefault((row["step"], row["layer"]), [(0.0, 0.0)]).append(
                (float(pred), row["gain"])
            )
        return [max(v, key=lambda t: t[0])[1] for v in grouped.values()]

    held = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "train.json"
        for layer in policy["layers"]:
            tmp.write_text(json.dumps([r for r in rows if r["layer"] != layer]))
            held.extend(score([r for r in rows if r["layer"] == layer], fit([tmp], 5)))

    def stat(a):
        return dict(
            positive=sum(x > 0 for x in a),
            skipped=a.count(0),
            negative=sum(x < 0 for x in a),
            mean_gain=mean(a),
        )

    info = dict(
        layers=39,
        heads=1560,
        nonempty_theta=int((t > 1e-20).any(-1).sum()),
        theta_min=float(t.min()),
        theta_max=float(t.max()),
        summary_heads_changed={key: sum(row[key] for row in records) for key in records[0]},
        **checks,
        replay_rows=len(rows),
        replay_steps=dict(Counter(x["step"] for x in rows)),
        replay_exact=policy == exact,
        replay_train=stat(score(rows, policy)),
        replay_held_layer=stat(held),
    )
    print(info)
    out = RUN / "calibration_v2"
    out.mkdir(exist_ok=True)
    save(out / "audit.json", info)


if __name__ == "__main__":
    audit()
