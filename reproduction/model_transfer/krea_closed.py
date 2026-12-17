"""Paired Krea validation with frozen calibration_v2 choices. No VBench prompts."""

import argparse
import json
import math
import time

import torch
from torch.nn import functional as F
from krea_calibrate import k, OUT, setup, reader_only
from krea_reuse import save

CASES = [("snow_ski", 919), ("reef_fish", 917)]
ARMS = ("original", "off", "scope", "quota", "combined", "swap_selected", "unit_risk")


class Policy:
    def __init__(self, rt, plan, arm, scorer, reader):
        self.rt = rt
        self.grid = plan["grid"] if arm in ("quota", "combined") else None
        self.by_prefix = plan["clean_by_prefix"] if arm == "clean_prefix" else None
        choice = plan["best"] if arm in ("scope", "combined") else arm
        self.layers = {str(i): {7, 19, 31} for i in range(5)}
        rt.scorer = scorer
        if choice == "off":
            self.layers = {str(i): set() for i in range(5)}
        if choice.endswith("_selected"):
            tag = choice.split("_")[0]
            self.layers = {s: set(layers) for s, layers in plan["scopes"][tag].items()}
            if tag == "reader":
                rt.scorer = reader
        rt.force = None

    def reset(self):
        self.rt.reset()

    def __call__(self, q, key, v, layer, chunk, step):
        rt = self.rt
        rt.layers = self.layers.get(step, ())
        share = 20
        if self.grid:
            if step == "clean":
                share = self.grid["clean"]["5"]
            else:
                alpha = min(1.0, (chunk - 2) / 4)
                share = (1 - alpha) * self.grid["early"][step] + alpha * self.grid["full"][step]
        if self.by_prefix and step == "clean" and chunk < -1:
            # Krea passes -(position+1) as the cache version for each clean block.
            share = self.by_prefix[str(-chunk - 1)]["quota"]
        rt.current_share = share / 49
        return rt(q, key, v, layer, chunk, step)


def compare(metric, x, y, ref, z):
    assert torch.equal(ref[:, :6], z[:, :6])
    mse = (ref.float() - z.float()).square()
    distances, sse = [], []
    for a, b in zip(x.split(4), y.split(4)):
        a, b = a.cuda().float(), b.cuda().float()

        def image(t):
            return F.interpolate(t / 255, (256, 384), mode="bilinear", align_corners=False) * 2 - 1

        distances.extend(metric(image(a), image(b)).flatten().tolist())
        sse.extend((a - b).square().mean((1, 2, 3)).tolist())
    result = dict(latent=mse.mean().item(), roll_latent=mse[:, 21:].mean().item())
    for tag, i, j in [("all", 0, 93), ("prefix80", 0, 80), ("sparse", 21, 81), ("roll", 81, 93)]:
        result[tag] = dict(
            lpips=sum(distances[i:j]) / (j - i),
            psnr=10 * math.log10(255**2 * (j - i) / max(sum(sse[i:j]), 1e-12)),
        )
    return result


@torch.inference_mode()
def main():
    import lpips

    plan = json.loads((OUT / "plan.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix-only", action="store_true")
    prefix = parser.parse_args().prefix_only
    if prefix:
        plan["clean_by_prefix"] = json.loads((OUT / "detail.json").read_text())["clean"]
    dest = OUT / "closed"
    dest.mkdir(exist_ok=True)
    runner, rt = setup()
    vae = k.upstream().WanVAEWrapper().cuda().bfloat16().eval()
    metric = lpips.LPIPS(net="alex").cuda().eval()
    trained = rt.parameters
    ones = {layer_id: (m, torch.ones_like(t), b) for layer_id, (m, t, b) in trained.items()}
    scorer, reader = rt.scorer, reader_only()

    def decode(z):
        torch.cuda.empty_cache()
        pix = vae.decode_to_pixel(z.cuda())[0]
        assert len(pix) == 93 and torch.isfinite(pix).all()
        return ((pix + 1) * 127.5).clamp(0, 255).byte().cpu()

    for name, seed in CASES:
        prompt = (
            name
            if name == "snow_ski"
            else k.REPO / f"profiling/conditional_scope/neighbors/{name}.pt"
        )
        source = OUT / f"{name}.pt"

        def run(arm):
            cached = dest / f"{name}_{arm}.pt"
            if cached.exists():
                return torch.load(cached, weights_only=True, map_location="cpu")
            if arm == "dense" and source.exists():
                return torch.load(source, map_location="cpu", weights_only=True)["latents"]
            rt.parameters = ones if arm == "unit_risk" else trained
            policy = None if arm == "dense" else Policy(rt, plan, arm, scorer, reader)
            print("start", name, arm)
            start = time.monotonic()
            z = runner.run(prompt, seed, 8, rt=policy, mode="exact")
            print("generated", name, arm, time.monotonic() - start)
            rt.reset()
            torch.save(z, cached)
            return z

        ref = run("dense")
        x = decode(ref)
        for arm in ("clean_prefix",) if prefix else ARMS:
            out = dest / f"{name}_{arm}.json"
            if out.exists():
                continue
            z = run(arm)
            row = compare(metric, x, decode(z), ref, z)
            print(name, arm, row)
            save(out, dict(name=name, seed=seed, arm=arm, **row))


if __name__ == "__main__":
    main()
