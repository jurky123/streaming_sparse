"""Fit per-layer, per-head K32/V8 and dense output B16 on target training records."""

import argparse
from pathlib import Path

import torch


def top_directions(cov, rank):
    _, vectors = torch.linalg.eigh(cov)
    return vectors[..., -rank:].flip(-1).float().contiguous()


def fit(paths, device):
    moments = {}
    for path in paths:
        row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        for name, key in [("key", "k"), ("value", "v"), ("output", "dense")]:
            x = row[key][0].transpose(0, 1).to(device=device, dtype=torch.float64)
            mean = x.mean(1)
            x = x - mean[:, None]
            moment = x.transpose(1, 2) @ x
            n = x.size(1)
            if name in moments:
                old_n, old_mean, old_moment = moments[name]
                diff = mean - old_mean
                moment += old_moment + diff[:, :, None] * diff[:, None, :] * (
                    old_n * n / (old_n + n)
                )
                mean = old_mean + diff * (n / (old_n + n))
                n += old_n
            moments[name] = n, mean, moment
    return {
        name: dict(
            count=n,
            center=mean.cpu().float(),
            basis=top_directions(m, {"key": 32, "value": 8, "output": 16}[name]).cpu(),
        )
        for name, (n, mean, m) in moments.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    by_layer = {}
    for folder in args.train_dirs:
        for path in folder.glob("chunk*_step*_layer*.pt"):
            layer = int(path.stem.split("_layer")[-1])
            by_layer.setdefault(layer, []).append(path)
    if not by_layer:
        raise ValueError("no dense training records")
    args.output.mkdir(parents=True, exist_ok=True)
    for layer, paths in sorted(by_layer.items()):
        torch.save(fit(sorted(paths), args.device), args.output / f"layer{layer}.pt")
