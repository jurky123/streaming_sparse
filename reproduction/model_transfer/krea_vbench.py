"""Krea 18+3, seed 701. Reuse the transfer pilot adapters and VBench scoring."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import krea as k
from krea_reuse import RUN, STUDY, save

sys.path.insert(0, str(Path(__file__).resolve().parent / "vbench_pilot"))
import manifest

DEST = RUN / "vbench"
METHODS = manifest.METHODS
FIRST = {732, 767, 718}


def plan():
    source = json.loads((manifest.RUN / "prompts.json").read_text())
    alt = next(
        p
        for p in json.loads((manifest.HIST / "prompts.json").read_text())
        if p["kind"] == "short" and p["i"] == 618
    )
    rows = []
    for p in source:
        if p["kind"] == "short" and p["i"] == 637:
            assert p["dimensions"] == alt["dimensions"]
            p = alt
        rows.append(p)
    assert len({(p["kind"], p["i"]) for p in rows}) == 51
    assert all(embedding(p).is_file() for p in rows)
    DEST.mkdir(parents=True, exist_ok=True)
    save(DEST / "prompts.json", rows)
    return rows


def embedding(p):
    return manifest.HIST / "embeddings" / f"{p['kind']}_{p['i']}.pt"


def path(p, method):
    return DEST / "videos/krea" / method / p["kind"] / f"{p['i']}_701.mp4"


def baseline(method, chunks, kind):
    import baselines

    baselines.RUN = RUN
    if method == "lightforcing":
        light = baselines.Light(3, k.FRAME, chunks, kind, k.dense)

        def route(q, key, v, layer, chunk, step, pos):
            # Keep the global sparsity schedule for a clean block's original generation index.
            index = chunk if step != "clean" else (chunk - min(chunk, 6) + pos if pos else 0)
            return light(q, key, v, layer, index, step)

        return route
    if method == "forcingkv":
        fkv = baselines.ForcingKV("krea", 3, k.FRAME, k.dense)

        def route(q, key, v, layer, chunk, step, pos):
            # Rebuild dynamic state along the same causal prefix as the clean replay.
            if layer == 0 and pos == 0 and step == "clean":
                fkv.extra.clear()
            return fkv(q, key, v, layer, pos, step)

        return route
    return None


@torch.inference_mode()
def reuse_metrics(vae):
    import lpips
    import torch.nn.functional as F

    if (STUDY / "pixels.json").exists():
        return
    metric = lpips.LPIPS(net="alex").cuda().eval()

    def decode(mode):
        z = torch.load(STUDY / f"forest_run_{mode}.pt", weights_only=True, map_location="cuda")
        pixels = vae.decode_to_pixel(z)[0]
        return ((pixels + 1) * 127.5).clamp(0, 255).byte().cpu()

    a, b = decode("full"), decode("incremental")
    assert len(a) == 105 and torch.equal(a[:81], b[:81])
    scores = []
    for start in (81, 93):
        x, y = [z[start : start + 12].cuda().float() for z in (a, b)]

        def image(t):
            return F.interpolate(t / 255, (256, 384), mode="bilinear", align_corners=False) * 2 - 1

        scores.append(
            dict(
                first_frame=start + 1,
                last_frame=start + 12,
                lpips=metric(image(x), image(y)).mean().item(),
                psnr=10 * torch.log10(255**2 / (x - y).square().mean()).item(),
            )
        )
    print("reuse metrics", scores, flush=True)
    save(STUDY / "pixels.json", scores)


@torch.inference_mode()
def generate(kind, rows):
    from transfer_preset import install_default

    if not (RUN / "matched_replay.json").is_file():
        raise ValueError("pending time-aligned swap calibration")

    if torch.cuda.mem_get_info()[0] < 75000 * 2**20:
        raise SystemExit("GPU busy")
    install_default(False)
    if not json.loads((STUDY / "paired.json").read_text())["equal_before_roll"]:
        raise ValueError("prefix equivalence failed")
    vae = k.upstream().WanVAEWrapper().cuda().bfloat16().eval()
    reuse_metrics(vae)
    runner = k.Runner(k.generator(), 18)
    from generate import write_video
    from attention import TargetAttention

    rt = TargetAttention(RUN / "modules", k.FRAME, k.DEPTH)
    rt.current_share = json.loads((RUN / "quota.json").read_text())["current_share"]
    k.enable_swap(rt, RUN)
    assert getattr(rt, "flex_quota", "0") == "0"
    n, chunks = (80, 7) if kind == "short" else (480, 41)
    for p in rows:
        for method in METHODS:
            out = path(p, method)
            info = out.with_suffix(".json")
            if info.exists() and out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            runner.baseline = baseline(method, chunks, kind)
            target = rt if method == "ours" else None
            print("START", kind, p["i"], method, flush=True)
            start = time.monotonic()
            z = runner.run(embedding(p), 701, chunks, target, mode="exact")
            sec = time.monotonic() - start
            if target:
                assert runner.calls["clean"] == 39 * (2 + 4 + 6 * (chunks - 7))
                assert sum(runner.calls[str(i)] for i in range(5)) == 195 * (chunks - 2)
                rt.reset()
            torch.cuda.empty_cache()
            pix = vae.decode_to_pixel(z.cuda())[0, :n]
            assert len(pix) == n and torch.isfinite(pix).all()
            rgb = ((pix + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu()
            del pix
            write_video(out, rgb)
            del rgb
            save(
                info,
                dict(
                    model="krea",
                    method=method,
                    prompt=p,
                    seed=701,
                    frames=n,
                    chunks=chunks,
                    generation_seconds=sec,
                    history=18,
                    mode="exact",
                    timings=runner.timings,
                    sparse_calls=runner.calls,
                    width=832,
                    height=480,
                    fps=16,
                ),
            )
            print("DONE", kind, p["i"], method, round(sec, 2), flush=True)


def score_batch(kind, first):
    import score

    score.RUN = DEST
    if first:
        # These three prompts cover every member of the three dimensions.
        assert kind == "short"
        rows = json.loads((DEST / "prompts.json").read_text())
        dims = set().union(
            *(p["dimensions"] for p in rows if p["kind"] == kind and p["i"] in FIRST)
        )
        assert {
            p["i"] for p in rows if p["kind"] == kind and dims.intersection(p["dimensions"])
        } == FIRST
        # Restrict only the manifest for early results. Split caches stay in this early run.
        early = DEST / "first"
        early.mkdir(exist_ok=True)
        save(early / "prompts.json", [p for p in rows if p["kind"] == kind and p["i"] in FIRST])
        if not (early / "videos").exists():
            (early / "videos").symlink_to(DEST / "videos", target_is_directory=True)
        score.RUN = early
    elif kind == "short":
        # The first batch exhausts these dimensions. Reuse their verified records.
        early = DEST / "first/scores/krea/short"
        for result in early.glob("*/*/result.json"):
            dest = DEST / "scores/krea/short" / result.parent.relative_to(early)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(result.parent, target_is_directory=True)
    score.score("krea", kind, METHODS, None)
    table = score.RUN / "scores/krea" / f"{kind}_{'-'.join(METHODS)}.csv"
    with table.open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == (12 if first else 64 if kind == "short" else 32)
    assert all(r["expected"] == r["valid"] and r["score"] for r in records)
    dims = sorted({r["dimension"] for r in records})
    with (score.RUN / f"{kind}_quality.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["method", *dims])
        for m in METHODS:
            values = {r["dimension"]: r["score"] for r in records if r["method"] == m}
            w.writerow([m, *[values[d] for d in dims]])
    from krea_report import report

    report(score.RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "generate", "score", "pixels"])
    parser.add_argument("--kind", choices=["short", "long"], default="short")
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    if args.stage == "pixels":
        reuse_metrics(k.upstream().WanVAEWrapper().cuda().bfloat16().eval())
    elif args.stage == "plan":
        print("prompt count", len(plan()))
    elif args.stage == "score":
        score_batch(args.kind, args.first)
    else:
        rows = [
            p
            for p in json.loads((DEST / "prompts.json").read_text())
            if p["kind"] == args.kind and (not args.first or p["i"] in FIRST)
        ]
        if any(
            not path(p, m).exists() or not path(p, m).with_suffix(".json").exists()
            for p in rows
            for m in METHODS
        ):
            generate(args.kind, rows)
