"""LongLive five-chunk paired scorer × layer experiment. One GPU, resumable per trajectory."""

from pathlib import Path
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from attention import TargetAttention, Swap, proposals
from capture import capture_dense
from step_fit import install, fit as fit_original
from teacher import TextEmbedding, encode_prompt, longlive

MODELS = Path(__file__).resolve().parents[3]
REPO = MODELS / "streaming_sparse"
ROOT = MODELS / "LongLive/LongLive2.0"
RUN = REPO / "artifacts/model_transfer/longlive"
OUT = RUN / "correction_study_v1"
PROMPTS = {
    "river_boat": "A wooden boat passes beneath a stone bridge on a quiet river, seen from the riverbank.",
    "pottery": "In a sunlit studio a potter shapes a bowl on a spinning wheel, hands moving steadily.",
    "coastal_train": "A blue passenger train follows the rocky coast, the camera panning as the cars pass.",
    "glasshouse": "A gardener waters flowering plants in a glass greenhouse as sunlight crosses the leaves.",
}
SCOPES = {"7": [7], "8": [8], "7+8": [7, 8], "seven": [4, 5, 7, 8, 9, 12, 29]}
TRAIN = [
    (p, s)
    for p in ("forest_run", "kitchen_cook", "river_boat", "pottery")
    for s in (113, 557)
]
DEV = [(p, s) for p in ("bird_flight", "snow_ski") for s in (821, 822)]
TEST = [(p, s) for p in ("coastal_train", "glasshouse") for s in (1201, 1202)]


def dump(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(p)


class ReaderValues:
    def __call__(self, features, values, valid, layer, head, step):
        self.values = values


def features(row):
    return row["feature"][:8] + [np.arcsinh(row["reader_gain"] * 1e4)]


def ridge(x, y):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1
    z = (x - mu) / sd
    w = np.linalg.solve(
        z.T @ z + 0.2 * len(y) * np.eye(x.shape[1]), z.T @ (y - y.mean())
    )
    return [mu.tolist(), sd.tolist(), w.tolist(), float(y.mean())]


def train(rows):
    steps = []
    for step in range(4):
        groups = defaultdict(list)
        for r in rows:
            if r["step"] == step:
                groups[
                    (
                        r["scene"],
                        r["seed"],
                        r["chunk"],
                        r["layer"],
                        r["head"],
                        r["tile"],
                    )
                ].append(r)
        xs = []
        ys = []
        means = []
        targets = []
        for group in groups.values():
            x = np.array([features(r) for r in group])
            y = np.array([r["gain"] for r in group])
            xs.extend(x - x.mean(0))
            ys.extend(y - y.mean())
            means.append(x.mean(0))
            targets.append(y.mean())
        steps.append(
            [
                ridge(np.array(means), np.array(targets)),
                ridge(np.array(xs), np.array(ys)),
            ]
        )
    return steps


class PairedSwap(ReaderValues):
    def __init__(self, weights):
        self.weights = [
            [
                [torch.tensor(x, device="cuda", dtype=torch.float32) for x in reg]
                for reg in pair
            ]
            for pair in weights
        ]

    def route(self, risk, mask, reader, own, layer, step, **kw):
        r, a, ok, f = proposals(risk, mask, reader, own, layer, step, **kw)
        x = torch.cat(
            [f[..., :8], torch.asinh(self.values * 1e4).reshape(*ok.shape, 1)], -1
        )
        center = (x * ok[..., None]).sum(2, keepdim=True) / ok.sum(
            2, keepdim=True
        ).clamp_min(1)[..., None]

        def pred(row, reg):
            mu, sd, w, b = reg
            return ((row - mu) / sd) @ w + b

        gate, rank = self.weights[step]
        score = pred(center, gate) + pred(x - center, rank)
        val, j = score.masked_fill(~ok, -torch.inf).max(-1, keepdim=True)
        trial = mask.scatter(-1, r.gather(-1, j), False).scatter(
            -1, a.gather(-1, j), True
        )
        return torch.where(val > 0, trial, mask)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)

    def text(scene):
        p = REPO / "profiling/clean_forward/embeddings" / (scene + ".pt")
        if p.exists():
            return TextEmbedding(p)
        p = OUT / (scene + ".pt")
        if not p.exists():
            emb = encode_prompt("longlive", ROOT, PROMPTS[scene])
            torch.save(emb.embedding.cpu(), p)
        return TextEmbedding(p)

    # Encode new scenarios before loading the generator and its KV caches.
    for scene in PROMPTS:
        text(scene)
    weights = torch.load(
        MODELS / "LongLive-2.0-5B/verified.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    pipe, generate, (frames, channels, height, width) = longlive(
        ROOT, weights, text("forest_run")
    )
    pipe.cuda().bfloat16().eval()
    adapter = TargetAttention(RUN / "modules", 880, 30)
    adapter.current_share = 0.375

    def noise(scene, seed):
        adapter.reset()
        pipe.text_encoder = text(scene).cuda().bfloat16()
        pipe.kv_cache_pos = None
        pipe.crossattn_cache_pos = None
        torch.manual_seed(seed)
        return torch.randn(
            1, 5 * frames, channels, height, width, device="cuda", dtype=torch.bfloat16
        )

    rows = []
    for idx, (scene, seed) in enumerate(TRAIN):
        file = OUT / f"replay_{scene}_{seed}.json"
        if not file.exists():
            print("replay", scene, seed, flush=True)
            dense = RUN / f"{scene}_{seed}"
            if not (dense / "x0_chunk4_step3.pt").exists():
                dense = OUT / f"dense_{scene}_{seed}"
                if not (dense / "complete").exists():
                    import tempfile

                    work = Path(tempfile.mkdtemp(dir=OUT)) / "dense"
                    with capture_dense(
                        pipe.generator, work, (), (), (), save_predictions=True
                    ):
                        generate(noise(scene, seed), 5)
                    (work / "complete").touch()
                    work.rename(dense)
            obs = ReaderValues()
            adapter.candidate_observer = obs
            original = pipe.generator.forward
            # At each step replay both priority layers and one rotating member of the old scope.
            extra = [4, 5, 9, 12, 29]
            samples = install(
                pipe.generator,
                adapter,
                dense,
                seed,
                7040,
                lambda chunk, step: {
                    7,
                    8,
                    extra[(idx + chunk + 2 * step) % len(extra)],
                },
            )
            try:
                with capture_dense(pipe.generator, None, (), (), (), adapter):
                    generate(noise(scene, seed), 5)
            finally:
                pipe.generator.forward = original
            dump(file, [dict(r, scene=scene, seed=seed) for r in samples])
        rows.extend(json.loads(file.read_text()))
    fitted = train(rows)
    dump(OUT / "candidate_weights.json", fitted)
    # Evaluate the alternative ranker out of scene using the same legal replay labels.
    diagnostics = []
    for scene in sorted({r["scene"] for r in rows}):
        fit = train([r for r in rows if r["scene"] != scene])
        old_fold = fit_original(
            [OUT / f"replay_{p}_{seed}.json" for p, seed in TRAIN if p != scene], 4
        )
        by = defaultdict(list)
        for r in rows:
            if r["scene"] == scene:
                by[
                    (r["seed"], r["chunk"], r["step"], r["layer"], r["head"], r["tile"])
                ].append(r)
        for key, group in by.items():
            x = np.array([features(r) for r in group])
            y = np.array([r["gain"] for r in group])

            def pred(t, reg):
                mu, sd, w, b = map(np.asarray, reg)
                return (t - mu) / sd @ w + b

            gate, rank = fit[key[2]]
            z = pred(x.mean(0), gate) + pred(x - x.mean(0), rank)
            mu, sd, w = map(np.asarray, old_fold["steps"][key[2]])
            old_x = np.array(
                [
                    r["feature"][:-2]
                    + [int(r["head"] == h) for h in old_fold["special_heads"]]
                    for r in group
                ]
            )
            old_scores = (old_x - mu) / sd @ w[:-1] + w[-1]
            diagnostics.append(
                dict(
                    scene=scene,
                    position=key,
                    old_refit_gain=float(
                        y[old_scores.argmax()] if old_scores.max() > 0 else 0
                    ),
                    old_refit_fired=bool(old_scores.max() > 0),
                    paired_rank_at_old_gate=float(
                        y[z.argmax()] if old_scores.max() > 0 else 0
                    ),
                    gain=float(y[z.argmax()] if z.max() > 0 else 0),
                    fired=bool(z.max() > 0),
                    uniform=float(y.mean() if z.max() > 0 else 0),
                    oracle=max(0, float(y.max())),
                )
            )
    dump(OUT / "local_holdout.json", diagnostics)
    from utils.wan_5b_wrapper import WanVAEWrapper
    import lpips

    vae = WanVAEWrapper().cuda().bfloat16().eval()
    metric = lpips.LPIPS(net="alex").eval().cuda()

    def pixels(z):
        return torch.nn.functional.interpolate(
            vae.decode_to_pixel(z).flatten(0, 1).float(),
            size=(256, 384),
            mode="bilinear",
            align_corners=False,
        )

    spec = json.loads((RUN / "policy.json").read_text())
    adapter.special_heads = tuple(spec["special_heads"])
    old = Swap([[torch.tensor(x, device="cuda") for x in p] for p in spec["steps"]])
    new = PairedSwap(fitted)

    def evaluate(cases, arms):
        all_scores = {}
        for scene, seed in cases:
            ref = None
            for name, scorer, scope in arms:
                file = OUT / f"video_{scene}_{seed}_{name}.json"
                if not file.exists():
                    print("video", scene, seed, name, flush=True)
                    if ref is None:
                        target = generate(noise(scene, seed), 5)
                        ref = pixels(target)
                    adapter.layers = set(scope)
                    adapter.scorer = scorer
                    adapter.candidate_observer = new if scorer is new else None
                    with capture_dense(pipe.generator, None, (), (), (), adapter):
                        z = generate(noise(scene, seed), 5)
                    pix = pixels(z)
                    vals = torch.cat(
                        [
                            metric(a, b).flatten()
                            for a, b in zip(pix.split(4), ref.split(4))
                        ]
                    )
                    dump(
                        file,
                        dict(
                            lpips=vals.mean().item(),
                            latent_mse=(z.float() - target.float())
                            .square()
                            .mean()
                            .item(),
                            prefix_lpips=vals[:125].mean().item(),
                            after_roll_lpips=vals[125:].mean().item(),
                        ),
                    )
                all_scores[(scene, seed, name)] = json.loads(file.read_text())
        return all_scores

    off = ("off", None, [])
    arms = [off] + [
        (f"{kind}_{scope}", scorer, layers)
        for scope, layers in SCOPES.items()
        for kind, scorer in (("old", old), ("paired", new))
    ]
    dev = evaluate(DEV, arms)

    def delta(scores, cases, arm):
        return [
            scores[p, s, arm]["lpips"] - scores[p, s, "off"]["lpips"] for p, s in cases
        ]

    deltas = {a[0]: delta(dev, DEV, a[0]) for a in arms[1:]}
    best = min(arms[1:], key=lambda a: np.mean(deltas[a[0]]))
    dump(OUT / "dev_selection.json", dict(selected=best[0], delta_lpips=deltas))
    alternatives = [a for a in arms[1:] if not a[0].endswith("_seven")]
    subset = min(alternatives, key=lambda a: np.mean(deltas[a[0]]))[0].split("_")[1]
    # Preserve the scorer and subset contrasts on independent prompts and seeds.
    names = {
        f"{kind}_{scope}" for kind in ("old", "paired") for scope in ("seven", subset)
    }
    test = evaluate(TEST, [off] + [a for a in arms if a[0] in names])
    final = {name: delta(test, TEST, name) for name in sorted(names)}
    dump(
        OUT / "holdout.json",
        dict(
            selected=best[0],
            delta_lpips=final,
            positive=bool(np.mean(final[best[0]]) < 0),
            improved=sum(x < 0 for x in final[best[0]]),
        ),
    )
    # Difference of paired effects, with smaller LPIPS preferable in every contrast.
    scorer = np.array(final["paired_seven"]) - final["old_seven"]
    scope = np.array(final["old_" + subset]) - final["old_seven"]
    joint = np.array(final["paired_" + subset]) - final["old_seven"]
    dump(
        OUT / "attribution.json",
        dict(
            subset=subset,
            cases=TEST,
            scorer_at_old_scope=scorer.tolist(),
            subset_at_old_scorer=scope.tolist(),
            interaction=(joint - scorer - scope).tolist(),
            joint=joint.tolist(),
        ),
    )
    if np.mean(deltas[best[0]]) < 0 and np.mean(final[best[0]]) < 0:
        kind, layer_choice = best[0].split("_")
        candidate = dict(spec, layers=SCOPES[layer_choice])
        if kind == "paired":
            candidate["paired_steps"] = fitted
        dump(OUT / "validated_candidate.json", candidate)
    print("holdout", final, flush=True)


if __name__ == "__main__":
    main()
