"""Single frozen candidate on the original Krea subset. Prior baselines are read only."""

import argparse
import time
import torch
from krea_choose import ROOT, SCOPE, SHARE, read, target
from krea_calibrate import k, setup
from krea_reuse import save
from krea_rank import OLD, DEST, report
from krea_vbench import embedding

FOCUS = {"appearance_style", "temporal_style", "color", "spatial_relationship"}


def prepare(stage):
    rows = read(OLD / "prompts.json")
    kind = "long" if stage == "long" else "short"
    chosen = [
        r
        for r in rows
        if r["kind"] == kind and (stage != "focus" or FOCUS.intersection(r["dimensions"]))
    ]
    assert len(chosen) == {"focus": 15, "short": 38, "long": 13}[stage]
    if stage == "focus":
        assert set().union(*(r["dimensions"] for r in chosen)) == FOCUS
    DEST.mkdir(parents=True, exist_ok=True)
    return kind, chosen


@torch.inference_mode()
def generate(kind, rows):
    config = read(ROOT / "frozen.json")
    assert config["share"] == SHARE and config["scope"] == SCOPE

    def path(row):
        return DEST / "videos/krea/ours" / kind / f"{row['i']}_701.mp4"

    pending = [
        p for p in rows if not (path(p).is_file() and path(p).with_suffix(".json").is_file())
    ]
    if not pending:
        return
    runner, rt = setup()
    cfg = target(rt, config["flags"])
    from generate import write_video

    vae = k.upstream().WanVAEWrapper().cuda().bfloat16().eval()
    n, chunks = (80, 7) if kind == "short" else (480, 41)
    print("candidate", config["selected"], config["flags"], "pending", len(pending))
    for p in pending:
        out = path(p)
        out.parent.mkdir(parents=True, exist_ok=True)
        before = read(OLD / "videos/krea/ours" / kind / out.with_suffix(".json").name)
        assert (
            before["prompt"] == p
            and before["frames"] == n
            and before["seed"] == 701
            and before["mode"] == "exact"
            and before["history"] == 18
        )
        print("START", kind, p["i"])
        start = time.monotonic()
        z = runner.run(embedding(p), 701, chunks, cfg, mode="exact")
        sec = time.monotonic() - start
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
            out.with_suffix(".json"),
            dict(
                model="krea",
                method="ours",
                seed=701,
                prompt=p,
                mode="exact",
                frames=n,
                chunks=chunks,
                history=18,
                generation_seconds=sec,
                timings=runner.timings,
                sparse_calls=runner.calls,
                width=832,
                height=480,
                fps=16,
                scope=SCOPE,
                flags=config["flags"],
                current_share=SHARE,
            ),
        )
        print("DONE", kind, p["i"], round(sec, 2))


def evaluate(kind, rows, stage):
    import score

    score.RUN = DEST
    manifest = read(OLD / "prompts.json")
    # Every task for a focus dimension is present here. Its result can be
    # reused by the complete short set without changing any denominator.
    save(DEST / "prompts.json", rows if stage == "focus" else manifest)
    score.score("krea", kind, ["ours"], None)
    results = report()
    assert (
        sum(r[0] == ("5s" if kind == "short" else "30s") for r in results)
        == {"focus": 4, "short": 16, "long": 8}[stage]
    )
    save(DEST / f"{stage}_done.json", dict(stage=stage, clips=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["generate", "score"])
    parser.add_argument("stage", choices=["focus", "short", "long"])
    args = parser.parse_args()
    kind, rows = prepare(args.stage)
    if args.task == "generate":
        generate(kind, rows)
    else:
        evaluate(kind, rows, args.stage)
