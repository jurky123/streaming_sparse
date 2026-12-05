"""Fit the per-denoising-step swap gain regressor from target generator x0 replays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def install(generator, adapter, dense_dir, seed, chunk_tokens, sample_layers=None):
    original = generator.forward
    rows = []
    previous = None
    step = 0

    def prediction(result):
        return result[1] if isinstance(result, tuple) else result

    def forward(*args, **kw):
        nonlocal previous, step
        start = kw.get("rope_start", kw.get("current_start"))
        if previous != start:
            step = 0
            previous = start
        c = start // chunk_tokens
        if not bool(kw["timestep"].any()):
            return original(*args, **kw)
        s = step
        step += 1
        if c < 2:
            return original(*args, **kw)
        ref = torch.load(
            dense_dir / f"x0_chunk{c}_step{s}.pt",
            map_location="cuda",
            weights_only=True,
        )
        base = original(*args, **kw)
        loss0 = (prediction(base).double() - ref).square().mean()
        layers = adapter.depth - 1
        heads = generator.model.blocks[0].self_attn.num_heads
        tiles = (chunk_tokens + 63) // 64
        positions = {
            1 + (seed + 7 * c + 11 * s) % layers,
            1 + (seed + 13 * c + 17 * s + layers // 2) % layers,
        }
        if sample_layers is not None:
            positions = sample_layers(c, s)
        for l in positions:
            h = (seed + 3 * c + 5 * s + l) % heads
            tile = (seed + 7 * c + 13 * s + 3 * l) % tiles
            adapter.layers = {l}
            for option in range(3):
                adapter.force = (h, tile, option)
                z = prediction(original(*args, **kw))
                feat, valid = adapter.record
                if valid[option]:
                    gain = (
                        loss0 - (z.double() - ref).square().mean()
                    ) / loss0.clamp_min(1e-12)
                    rows.append(
                        dict(
                            step=s,
                            layer=l,
                            head=h,
                            feature=feat[option],
                            gain=gain.item(),
                            **(
                                {
                                    "chunk": c,
                                    "tile": tile,
                                    "option": option,
                                    "reader_gain": adapter.candidate_observer.values[
                                        option
                                    ].item(),
                                }
                                if adapter.candidate_observer is not None
                                else {}
                            ),
                        )
                    )
            adapter.force = None
            adapter.layers = set()
        restored = original(*args, **kw)
        if not torch.equal(prediction(base), prediction(restored)):
            raise RuntimeError("same-step replay changed the uncorrected output")
        return restored

    generator.forward = forward
    return rows


def fit(files, steps):
    rows = [r for f in files for r in json.loads(f.read_text())]
    step_weights = []
    # Select head indicators exclusively from the training trajectories.
    head_ids = sorted(
        {r["head"] for r in rows},
        key=lambda h: -np.mean([r["gain"] for r in rows if r["head"] == h]),
    )[:2]
    if len(head_ids) != 2:
        raise ValueError("insufficient training head coverage")
    for step in range(steps):
        sample = [r for r in rows if r["step"] == step]
        x = np.array(
            [
                r["feature"][:-2] + [int(r["head"] == h) for h in head_ids]
                for r in sample
            ]
        )
        y = np.array([r["gain"] for r in sample])
        mean = x.mean(0)
        sd = x.std(0)
        sd[sd < 1e-5] = 1
        xx = (x - mean) / sd
        w = np.linalg.solve(
            xx.T @ xx + 0.2 * len(y) * np.eye(x.shape[1]), xx.T @ (y - y.mean())
        )
        step_weights.append([mean.tolist(), sd.tolist(), [*w, y.mean()]])
    return dict(steps=step_weights, special_heads=head_ids, layers=[])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(fit(a.files, a.steps), indent=2))
