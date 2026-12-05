"""Select the correction layers using paired closed-loop target-model LPIPS."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import lpips
import torch
from torch.nn.functional import interpolate
from teacher import TextEmbedding, causvid, longlive
from attention import TargetAttention, Swap
from capture import capture_dense


@torch.inference_mode()
def run(args):
    root = args.root.resolve()
    out = args.run.resolve()
    weights = torch.load(
        args.checkpoint.resolve(), map_location="cpu", weights_only=True, mmap=True
    )
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    os.chdir(root)
    cases = [
        ("city_walk", 721),
        ("short_721", 721),
        ("city_walk", 722),
        ("short_721", 722),
    ]

    def embedding(scene):
        if scene == "short_721":
            return (
                repo.parent
                / ".tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt"
            )
        return repo / "profiling/clean_forward/embeddings" / f"{scene}.pt"

    builder = longlive if args.model == "longlive" else causvid
    pipe, generate, (frames, c, h, w) = builder(
        root, weights, TextEmbedding(embedding("city_walk"))
    )
    pipe.to(device="cuda", dtype=torch.bfloat16).eval()
    if args.model == "longlive":
        from utils.wan_5b_wrapper import WanVAEWrapper

        vae = WanVAEWrapper()
    else:
        from causvid.models.wan.wan_wrapper import WanVAEWrapper

        vae = WanVAEWrapper("T2V-14B")
    vae = vae.cuda().bfloat16().eval()
    metric = lpips.LPIPS(net="alex").eval().cuda()
    depth = len(pipe.generator.model.blocks)
    rt = TargetAttention(out / "modules", h * w // 4, depth)
    spec = (
        {} if args.select_quota else json.loads((out / "step_weights.json").read_text())
    )
    if not args.select_quota:
        quota = json.loads((out / "quota.json").read_text())
        rt.current_share = quota["current_share"]
        rt.budget_fraction = quota["budget_fraction"]
        spec.update(current_share=rt.current_share, budget_fraction=rt.budget_fraction)
        rt.scorer = Swap(
            [
                [torch.tensor(x, device="cuda") for x in params]
                for params in spec["steps"]
            ]
        )
        rt.special_heads = tuple(spec["special_heads"])
    folder = out / "layer_selection"
    folder.mkdir(exist_ok=True)

    def evaluate(scene, seed, scope, reference):
        rt.reset()
        if args.model == "causvid":
            pipe.kv_cache1 = None
            pipe.crossattn_cache = None
        else:
            pipe.kv_cache_pos = None
            pipe.crossattn_cache_pos = None
        torch.manual_seed(seed)
        noise = torch.randn(
            1, frames * args.chunks, c, h, w, device="cuda", dtype=torch.bfloat16
        )
        if scope is None:
            z = generate(noise, args.chunks)
        else:
            rt.layers = set(scope)
            # No tensor capture during scope selection.
            with capture_dense(pipe.generator, None, (), (), (), rt):
                z = generate(noise, args.chunks)
        pixels = vae.decode_to_pixel(z).flatten(0, 1).float()
        pixels = interpolate(
            pixels, size=(256, 384), mode="bilinear", align_corners=False
        )
        if reference is None:
            return z.cpu(), pixels.cpu()
        target, video = reference
        values = []
        for i in range(0, len(pixels), 4):
            values.extend(
                metric(pixels[i : i + 4], video[i : i + 4].cuda()).flatten().tolist()
            )
        return dict(
            lpips=sum(values) / len(values),
            latent_mse=(z.float().cpu() - target.float()).square().mean().item(),
        )

    def score(cases, scopes):
        result = []
        for scene, seed in cases:
            pipe.text_encoder = TextEmbedding(embedding(scene)).cuda().bfloat16()
            ref = evaluate(scene, seed, None, None)
            for name, scope in scopes:
                file = folder / f"{scene}_{seed}_{args.chunks}chunks_{name}.json"
                if args.select_quota:
                    rt.budget_fraction, rt.current_share = map(float, name.split("_"))
                if not file.exists():
                    data = evaluate(scene, seed, scope, ref)
                    file.write_text(json.dumps(data))
                result.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        chunks=args.chunks,
                        scope=name,
                        **json.loads(file.read_text()),
                    )
                )
        return result

    if args.select_quota:
        grid = sorted(set([0.42] + [i / 8 for i in range(9)]))
        budget_cases = [
            (p, s) for p in ("forest_run", "kitchen_cook") for s in (231, 331)
        ]
        configs = [
            (fraction, share) for fraction in (0.05, 0.075, 0.10) for share in grid
        ]
        trials = score(
            budget_cases, [(f"{fraction}_{share}", []) for fraction, share in configs]
        )
        means = {row["scope"]: 0.0 for row in trials}
        for row in trials:
            means[row["scope"]] += row["lpips"] / len(budget_cases)
        best = min(means, key=means.get)
        fraction, share = map(float, best.split("_"))
        (out / "quota.json").write_text(
            json.dumps(
                dict(budget_fraction=fraction, current_share=share, lpips=means),
                indent=2,
            )
        )
        return
    dev = score(cases, [("off", [])] + [(str(l), [l]) for l in range(1, depth)])
    means = {
        l: sum(r["lpips"] for r in dev if r["scope"] == str(l)) / len(cases)
        for l in range(1, depth)
    }
    spec["layers"] = sorted(sorted(means, key=means.get)[: (depth - 1) // 4])
    (out / "policy.json").write_text(json.dumps(spec, indent=2))
    holdout = [
        ("bird_flight", 917),
        ("snow_ski", 917),
        ("bird_flight", 919),
        ("snow_ski", 919),
    ]
    # Observe at least one actual KV roll on each held-out trajectory.
    args.chunks = max(args.chunks, 5 if args.model == "longlive" else 8)
    scores = dev + score(holdout, [("off", []), ("selected", spec["layers"])])
    with (out / "scope_results.csv").open("w") as f:
        writer = csv.DictWriter(f, scores[0])
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["longlive", "causvid"])
    for name in ("root", "checkpoint", "run"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--select-quota", action="store_true")
    p.add_argument("--chunks", type=int, default=4)
    run(p.parse_args())
