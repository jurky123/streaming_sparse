"""Offline Krea Realtime Video 14B pilot. Run in a dedicated Python process."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "artifacts/model_transfer/krea"
WEIGHT = ROOT / "krea-realtime-video-14b.safetensors"
FRAME, BLOCK, DEPTH = 1560, 4680, 40
sys.path[:0] = [str(ROOT / "upstream"), str(REPO)]


def upstream():
    # Import just the upstream Wan code, without the web server's dotenv settings.
    folder = REPO.parent / ".tools/streaming-sparse-assets/wan_models"
    sys.modules.setdefault(
        "settings", SimpleNamespace(MODEL_FOLDER=os.getenv("MODEL_FOLDER", str(folder)))
    )
    from utils import wan_wrapper

    return wan_wrapper


def generator(inspect=False):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    wan = upstream()
    cls = wan.CausalWanModel
    with init_empty_weights():
        model = cls(dim=5120, ffn_dim=13824, num_heads=40, num_layers=DEPTH)
    with patch.object(cls, "from_pretrained", return_value=model):
        gen = wan.WanDiffusionWrapper(
            model_name="Wan2.1-T2V-14B", is_causal=True, timestep_shift=5.0
        )
    model.num_frame_per_block = 3
    model.block_mask = None
    if inspect:
        with WEIGHT.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        spec = {k: v["shape"] for k, v in header.items() if k != "__metadata__"}
        expected = {k: list(v.shape) for k, v in gen.state_dict().items()}
        assert expected == spec, [
            k for k in expected.keys() | spec.keys() if expected.get(k) != spec.get(k)
        ][:10]
        assert not model.freqs.is_meta
        print("Matched", len(spec), "checkpoint tensors", model.freqs.shape)
        return gen
    if Path(str(WEIGHT) + ".aria2").exists():
        raise RuntimeError("Krea checkpoint download in progress")
    gen.load_state_dict(load_file(WEIGHT), strict=True, assign=True)
    gen.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)
    for block in model.blocks:
        attn = block.self_attn
        attn.fuse_projections()
        del attn.q, attn.k, attn.v
    return gen


def schedule(gen, device):
    grid = torch.cat((gen.scheduler.timesteps.cpu(), torch.zeros(1))).to(device)
    return grid[1000 - torch.linspace(1000, 0, 5, device=device).long()]


def dense(q, k, v):
    return (
        F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        .transpose(1, 2)
        .contiguous()
    )


def capture(folder, layer, step, q, k, v, y):
    # One rotating Q64 per stage, plus a disjoint tile to select the quota.
    tiles = q.size(1) // 64
    first = 64 * ((13 * layer + 5) % tiles)
    second = (first + 64 * (tiles // 2)) % (64 * tiles)

    def cpu(x):
        return x.detach().contiguous().cpu()

    torch.save(
        dict(
            q=cpu(q[:, first : first + 64]),
            k=cpu(k),
            v=cpu(v),
            dense=cpu(y[:, first : first + 64]),
            query_start=first,
            current_tokens=q.size(1),
            probe_start=second,
            probe=cpu(q[:, second : second + 64]),
            ref=cpu(y[:, second : second + 64]),
        ),
        folder / f"step{step}_layer{layer}.pt",
    )


def clean_context(outputs, frames):
    # The sink is always the first latent, even after the first eviction.
    tail = torch.cat(outputs[-(frames // 3) :], dim=1)
    return torch.cat((outputs[0][:, :1], tail[:, 1:]), dim=1)


class Runner:
    def __init__(self, gen, history_frames=3):
        self.gen = gen
        self.history_frames = history_frames
        self.calibration_chunk = max(2, history_frames // 3)
        self.times = schedule(gen, "cuda")
        print("schedule", self.times.tolist())
        for layer, block in enumerate(gen.model.blocks):
            block.self_attn.register_forward_pre_hook(
                lambda mod, args, idx=layer: setattr(self, "layer", idx)
            )
        self.kv = [
            {
                name: torch.empty(
                    1, (history_frames + 3) * FRAME, 40, 128, device="cuda", dtype=torch.bfloat16
                )
                for name in ("k", "v")
            }
            for _ in gen.model.blocks
        ]
        self.target = None
        self.baseline = None
        self.observe = None

    def shift_history(self):
        # Experimental approximation: retain hidden states, move past K back
        # three temporal positions, and leave the anchor at RoPE position 0.
        end = (self.history_frames - 3) * FRAME
        rotation = self.gen.model.freqs[3, :22].conj()
        for cache in self.kv:
            src = slice(FRAME + BLOCK, end + BLOCK)
            dst = slice(FRAME, end)
            keys = cache["k"][:, src].clone()
            z = torch.view_as_complex(keys[..., :44].double().unflatten(-1, (-1, 2)))
            keys[..., :44] = torch.view_as_real(z * rotation).flatten(-2)
            cache["k"][:, dst] = keys
            cache["v"][:, dst] = cache["v"][:, src].clone()
            cache.update(local_end_index=end, global_end_index=end)

    def rebuild(self, outputs, mode):
        context = clean_context(outputs, self.context_blocks * 3)
        first = 0
        # Rebuild once at the dense-to-sparse boundary. Before eviction,
        # earlier causal clean blocks are unchanged on all later calls.
        if mode != "full" and self.chunk > 2:
            if self.chunk == self.context_blocks:
                first = self.context_blocks - 1
            elif mode == "incremental":
                self.shift_history()
                first = self.context_blocks - 1
        for pos in range(first, self.context_blocks):
            self.predict(context[:, pos * 3 : pos * 3 + 3], "clean", pos)
        return self.context_blocks - first

    def attention(self, q, k, v):
        layer, step = self.layer, self.step
        if self.observe is not None and layer > 0 and self.chunk == 7 and step == "0":
            self.observe(layer, q, k)
        if self.baseline is not None:
            return self.baseline(q, k, v, layer, self.chunk, step, self.position)
        if self.chunk < 2 or layer == 0:
            return dense(q, k, v)
        clean = step == "clean"
        assert (q.size(1), k.size(1)) == (BLOCK, (self.position + 1) * BLOCK)
        if self.rt is None:
            y = dense(q, k, v)
            final_clean = clean and self.position + 1 == self.context_blocks
            if (
                self.records
                and self.chunk == self.calibration_chunk
                and (final_clean or step == str(layer % 5))
            ):
                offset = FRAME if clean and self.position == 0 else 0
                capture(self.records, layer, step, q[:, offset:], k, v, y[:, offset:])
            return y
        self.calls[step] += 1
        if clean and self.position == 0:
            # First-frame queries see the entire clean block. Remaining queries
            # have their own page in the two-frame suffix and no extra history.
            anchor = dense(q[:, :FRAME], k, v)
            rest = self.rt(q[:, FRAME:], k, v, layer, -1, step)
            return torch.cat((anchor, rest), 1)
        if clean:
            return self.rt(q, k, v, layer, -1 - self.position, step)
        self.rt.force = self.target[1:] if self.target and layer == self.target[0] else None
        return self.rt(q, k, v, layer, self.chunk, step)

    def predict(self, x, step, position=None):
        self.step = step
        clean = step == "clean"
        self.position = position if clean else self.context_blocks
        if self.position == 0:
            for cache in self.kv:
                cache.update(local_end_index=0, global_end_index=0)
        # Each clean Q block sees its full prefix, never a later clean block.
        start = self.position * BLOCK
        time_id = 0 if clean else self.times[int(step)]
        return self.gen(
            noisy_image_or_video=x,
            conditional_dict=self.cond,
            timestep=torch.ones(1, 3, device="cuda", dtype=torch.long) * time_id,
            kv_cache=self.kv,
            crossattn_cache=self.cross,
            current_start=start,
        )[1]

    @torch.inference_mode()
    def run(
        self,
        prompt,
        seed,
        chunks,
        rt=None,
        records=None,
        replay=None,
        mode="full",
        noise_chunks=None,
    ):
        from wan.modules import causal_model

        self.rt, self.records, self.calls = rt, records, Counter()
        if rt:
            rt.reset()
        self.cross = [dict(is_init=False) for _ in self.kv]
        self.timings = []
        text = torch.load(
            prompt
            if isinstance(prompt, Path)
            else REPO / f"profiling/clean_forward/embeddings/{prompt}.pt",
            weights_only=True,
            map_location="cuda",
        )
        self.cond = dict(prompt_embeds=text.bfloat16().contiguous())
        rng = torch.Generator(device="cuda").manual_seed(seed)

        def noise(*shape):
            return torch.randn(
                *shape, 16, 60, 104, device="cuda", generator=rng, dtype=torch.bfloat16
            )

        # The same generator feeds subsequent re-noising, so a truncated
        # replay must still draw the teacher's full initial noise tensor.
        source = noise(1, 3 * (noise_chunks or chunks))[:, : 3 * chunks]
        outputs = []
        with patch.object(causal_model, "attention", self.attention):
            for self.chunk, x in enumerate(source.split(3, dim=1)):
                start = time.monotonic()
                self.context_blocks = min(self.chunk, self.history_frames // 3)
                blocks = self.rebuild(outputs, mode) if outputs else 0
                for i in range(len(self.times)):
                    if replay is not None and self.chunk == self.calibration_chunk:
                        pred = replay(self, x, i)
                    else:
                        pred = self.predict(x, str(i))
                    if records and self.chunk == self.calibration_chunk:
                        torch.save(pred.cpu(), records / f"x0_{i}.pt")
                    if i + 1 < len(self.times):
                        next_t = self.times[i + 1] * torch.ones(3, device="cuda", dtype=torch.long)
                        x = self.gen.scheduler.add_noise(
                            pred.flatten(0, 1), noise(3), next_t
                        ).unflatten(0, (1, 3))
                outputs.append(pred)
                print("chunk", self.chunk, "rms", pred.float().square().mean().sqrt().item())
                self.timings.append(dict(clean=blocks, seconds=time.monotonic() - start))
        result = torch.cat(outputs, 1)
        assert torch.isfinite(result).all()
        return result.cpu()


def fit_modules_krea(folder):
    import random
    from fit_bases import fit
    from fit_modules import AdaptivePhi, LocalReader, fit_layer

    modules, bases = folder / "modules", folder / "bases"
    modules.mkdir(exist_ok=True)
    bases.mkdir(exist_ok=True)
    torch.manual_seed(113)
    phi, reader = AdaptivePhi().cuda(), LocalReader().cuda()
    opt = torch.optim.Adam([*phi.parameters(), *reader.parameters()], lr=1e-4)
    for layer in range(1, DEPTH):
        paths = sorted((folder / "records").glob(f"step*_layer{layer}.pt"))
        assert len(paths) == 2
        random.Random(113 + layer).shuffle(paths)
        torch.save(fit(paths, "cuda"), bases / f"layer{layer}.pt")
        fit_layer(layer, paths, bases, FRAME, phi, reader, opt, modules)
        print("fitted layer", layer)
    torch.save(
        dict(phi=phi.cpu().state_dict(), reader=reader.cpu().state_dict()), modules / "reader.pt"
    )


@torch.no_grad()
def quota(rt, folder, history_frames=3):
    from paging import PageLayout
    from summary import build, page_terms, risk_features

    layout = PageLayout(FRAME, (history_frames - 1) * FRAME, BLOCK)
    a, h, c = layout.pages
    total = sum(layout.slots(0.1, 0.5))
    errors = {round(total * i / 12): 0.0 for i in range(3, 11)}
    energy = 0.0
    for layer, (model, theta, _) in rt.parameters.items():
        rec = torch.load(
            folder / "records" / f"step{layer % 5}_layer{layer}.pt",
            map_location="cuda",
            weights_only=True,
        )
        rows = torch.linspace(0, 63, 16, device="cuda").round().long()
        q = rec["probe"][0, rows].transpose(0, 1).float()
        y = rec["ref"][0, rows].transpose(0, 1).float()
        k, valid = layout.pack(rec["k"])
        v, _ = layout.pack(rec["v"])
        k, v = (x[0].permute(2, 0, 1, 3) for x in (k, v))
        s, n = build(model, k, v, valid, c)
        lz, ex, ls, ap = page_terms(q, k, v, valid, s, n, model.basis)
        risk = (risk_features(q, s, n) * theta[:, None, None]).sum(-1).mean(1)
        risk[:, a + h + rec["probe_start"] // 64] = torch.inf

        def rank(scores):
            return scores.argsort(-1, descending=True).argsort(-1)

        rh, rc = rank(risk[:, a : a + h]), rank(risk[:, a + h :])
        energy += y.square().sum().item()
        for nc in errors:
            nh = total - nc
            use = torch.cat((torch.ones_like(risk[:, :a], dtype=torch.bool), rh < nh, rc < nc), -1)[
                :, None
            ]
            z = torch.where(use, lz, ls)
            out = (z.softmax(-1)[..., None] * torch.where(use[..., None], ex, ap)).sum(2)
            errors[nc] += (out - y).square().sum().item()
    choice = min(errors, key=errors.get)
    spec = dict(
        current_pages=choice,
        history_pages=total - choice,
        current_share=choice / total,
        nmse={n: err / energy for n, err in errors.items()},
    )
    print("quota", spec)
    (folder / "quota.json").write_text(json.dumps(spec, indent=2))
    return spec


def fit_swap(runner, rt, folder, layers=(7, 19, 31), reference=None):
    from step_fit import fit

    rows = []

    def replay(r, x, i):
        ref = torch.load(folder / "records" / f"x0_{i}.pt", map_location="cuda", weights_only=True)
        base = r.predict(x, str(i))
        for layer in layers:
            head, tile = (layer + 7 * i) % 40, (layer * 5 + 13 * i) % 73
            rt.layers = {layer}

            def loss(option):
                r.target = (layer, head, tile, option)
                return (r.predict(x, str(i)).double() - ref).square().mean()

            # Control and interventions use the identical single-head backend on this layer.
            loss0 = loss(None)
            features, valid = rt.record
            for option, ok in enumerate(valid):
                if ok:
                    gain = ((loss0 - loss(option)) / loss0.clamp_min(1e-12)).item()
                    rows.append(
                        dict(
                            step=i,
                            layer=layer,
                            head=head,
                            tile=tile,
                            option=option,
                            feature=features[option],
                            gain=gain,
                        )
                    )
            rt.layers = set()
            r.target = None
        assert torch.equal(r.predict(x, str(i)), base)
        print("step replay", i, "total samples", len(rows))
        return base

    output = runner.run(
        "forest_run",
        113,
        runner.calibration_chunk + 1,
        rt,
        replay=replay,
        mode="exact",
        noise_chunks=None if reference is None else reference.size(1) // 3,
    )
    if reference is not None:
        assert torch.equal(output[:, :6], reference[:, :6])
    samples = folder / "replays.json"
    samples.write_text(json.dumps(rows, indent=2, allow_nan=False))
    policy = fit([samples], 5)
    policy["layers"] = list(layers)
    (folder / "policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False))


def enable_swap(rt, folder):
    from attention import Swap

    spec = json.loads((folder / "policy.json").read_text())
    rt.layers = set(spec["layers"])
    rt.special_heads = tuple(spec["special_heads"])
    rt.scorer = Swap(
        [
            [torch.tensor(t, device="cuda", dtype=torch.float32) for t in row]
            for row in spec["steps"]
        ]
    )


@torch.inference_mode()
def evaluate(folder, chunks):
    import math
    import subprocess
    import lpips

    vae = upstream().WanVAEWrapper().cuda().bfloat16().eval()
    metric = lpips.LPIPS(net="alex").cuda().eval()
    n = 12 * chunks - 4

    def load(name):
        latent = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        pixels = vae.decode_to_pixel(latent.cuda())[0, :n]
        assert len(pixels) == n and torch.isfinite(pixels).all()
        return latent, ((pixels + 1) * 127.5).clamp(0, 255).byte().cpu()

    ref, a = load("dense")
    out, b = load("ours")
    assert torch.equal(ref[:, :6], out[:, :6])
    mse = (ref.float() - out.float()).square()
    distances, sse = [], []
    for pair in zip(a.split(4), b.split(4)):
        x, y = [t.cuda().float() for t in pair]

        def image(t):
            return F.interpolate(t / 255, (256, 384), mode="bilinear", align_corners=False) * 2 - 1

        distances.extend(metric(image(x), image(y)).flatten().tolist())
        sse.extend((x - y).square().mean((1, 2, 3)).tolist())

    def scores(start):
        return dict(
            lpips=sum(distances[start:]) / (n - start),
            psnr=10 * math.log10(255**2 * (n - start) / max(sum(sse[start:]), 1e-12)),
        )

    results = dict(
        prompt="city_walk",
        seed=722,
        frames=n,
        full=scores(0),
        after21=scores(21),
        latent_mse=mse.mean().item(),
        latent_mse_after6=mse[:, 6:].mean().item(),
    )
    print(results)
    (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1664x480",
        "-r",
        "16",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-threads",
        "4",
        str(folder / "dense_vs_ours.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for left, right in zip(a, b):
            proc.stdin.write(torch.cat((left, right), 2).permute(1, 2, 0).numpy().tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "pilot", "evaluate"])
    parser.add_argument("--chunks", type=int, default=7)
    parser.add_argument("--history-frames", type=int, choices=(3, 18), default=3)
    args = parser.parse_args()
    if args.stage == "inspect":
        with patch("torch.cuda.current_device", return_value=0):
            print(schedule(generator(True), "cpu"))
        return
    if args.chunks < 3:
        parser.error("at least three chunks required")
    if torch.cuda.mem_get_info()[0] < 75000 * 2**20:
        raise SystemExit("GPU busy")
    run = ROOT / ("pilot" if args.history_frames == 3 else "history18")
    folder = run / f"city_walk_722_{args.chunks}"
    if args.stage == "evaluate":
        evaluate(folder, args.chunks)
        return
    from transfer_preset import install_default

    install_default(False)
    if os.getenv("TRANSFER_FLEX_QUOTA", "0") != "0":
        raise ValueError("Krea pilot uses fixed partition quotas")
    folder.mkdir(parents=True, exist_ok=True)
    runner = Runner(generator(), args.history_frames)
    from attention import TargetAttention

    records = run / "records"
    records.mkdir(exist_ok=True)
    if not (records / "x0_4.pt").exists():
        runner.run("forest_run", 113, runner.calibration_chunk + 1, records=records)
    if not (run / "modules/reader.pt").exists():
        fit_modules_krea(run)
    rt = TargetAttention(run / "modules", FRAME, DEPTH)
    spec = run / "quota.json"
    rt.current_share = (
        json.loads(spec.read_text()) if spec.exists() else quota(rt, run, args.history_frames)
    )["current_share"]
    if not (run / "policy.json").exists():
        fit_swap(runner, rt, run)
    enable_swap(rt, run)
    for name, target in (("dense", None), ("ours", rt)):
        file = folder / f"{name}.pt"
        if file.exists():
            continue
        print("held out", name)
        start = time.monotonic()
        z = runner.run("city_walk", 722, args.chunks, target)
        report = dict(seconds=time.monotonic() - start, sparse_calls=runner.calls)
        if target:
            expected = Counter({str(i): 39 * (args.chunks - 2) for i in range(5)})
            expected["clean"] = 39 * sum(
                min(c, args.history_frames // 3) for c in range(2, args.chunks)
            )
            assert runner.calls == expected
        print(report)
        (folder / f"{name}.json").write_text(json.dumps(report, indent=2))
        torch.save(z, file)


if __name__ == "__main__":
    main()
