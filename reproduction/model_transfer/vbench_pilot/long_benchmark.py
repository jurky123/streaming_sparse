"""Warm, paired 480-frame timings on the pilot's four target-native paths."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from manifest import ASSETS
from generate import (
    BASE,
    HIST,
    RUN,
    TextEmbedding,
    build_longlive,
    causvid,
    TargetAttention,
    Swap,
    capture_dense,
)
from baselines import baseline
from transfer_preset import HOT_STAGES, attention_updates, default_switches, sxm_switches

# Every method occupies each position once and each ordered adjacency occurs once.
ORDER = ("forcingkv", "ours", "dense", "lightforcing")
SCHEDULE = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]


def hot_switches(method, five=False):
    """Keep shared backbone flags fixed during a single-input kernel comparison."""
    for key in attention_updates(False):
        os.environ.pop(key, None)
    if method == "default":
        os.environ.update(attention_updates(five))
        method = "online"
    enabled = method in HOT_STAGES
    for stage, keys in HOT_STAGES.items():
        for key in keys:
            os.environ["TRANSFER_" + key] = "1" if enabled else "0"
        if stage == method:
            enabled = False


def setup(name, embedding):
    five = name == "longlive"
    root = BASE / ("LongLive/LongLive2.0" if five else "CausVid-Plus")
    sys.path.insert(0, str(root))
    os.chdir(root)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    weights = torch.load(
        BASE / ("LongLive-2.0-5B/verified.pt" if five else "CausVid-Plus-14B/causal_model.pt"),
        mmap=True,
        map_location="cpu",
        weights_only=True,
    )
    pipe, generate, shape = (build_longlive if five else causvid)(root, weights, embedding)
    pipe.to(device="cuda", dtype=torch.bfloat16).eval()
    return pipe, generate, shape, setup_target(name, shape[2] * shape[3] // 4)


def setup_target(name, frame):
    five = name == "longlive"
    assets = ASSETS
    rt = TargetAttention(assets / name / "modules", frame, 30 if five else 40)
    policy = assets / "correction_joint85" / name / ("validated_candidate.json" if five else "policy.json")
    spec = json.loads(policy.read_text())
    rt.layers = set(spec["layers"])
    rt.special_heads = tuple(spec["special_heads"])
    rt.current_share = spec["current_share"]
    rt.budget_fraction = spec["budget_fraction"]
    rt.scorer = Swap([[torch.tensor(x, device="cuda") for x in s] for s in spec["steps"]])
    rt.batch_reader_policy = True
    if not five:
        rt.packed_cache_last_layer = 2
    return rt


def apply_transfer(settings):
    # Restore each model's own launch configuration before setup and replay.
    for key in list(os.environ):
        if key.startswith("TRANSFER_"):
            del os.environ[key]
    os.environ.update(settings)


def checksum(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("model", choices=("longlive", "causvid"))
    args.add_argument("out", type=Path)
    profiles = args.add_mutually_exclusive_group()
    profiles.add_argument("--profile", action="store_true")
    profiles.add_argument("--with-profile", action="store_true")
    args.add_argument("--shared", action="store_true",
                      help="Enable the same SM80 backbone kernels for all methods.")
    args.add_argument("--linear", action="store_true",
                      help="Include --shared and shape-specific BF16 cuBLASLt kernels for all methods.")
    args.add_argument("--hot", nargs="+", choices=("old", *HOT_STAGES, "sxm", "default", "dense", "lightforcing", "forcingkv", "stream_torch"),
                      help="One 30 s input, ID 7 seed 701. Warm up through the first full window.")
    args.add_argument("--hot-pairs", action="store_true",
                      help="Use two prompts and two seeds in alternating order for noisy hot timings.")
    args.add_argument("--native-light", action="store_true",
                      help="Run only LightForcing in a fresh target backbone without transfer optimizations.")
    args.add_argument("--separate-backbones", action="store_true",
                      help="Alternate independent 5B backbones for online, sxm, default and native LightForcing.")
    opt = args.parse_args()
    methods = set(opt.hot or ())
    tuned_methods = {"sxm", "default"}
    if opt.model == "longlive" and methods == tuned_methods:
        opt.separate_backbones = True
    if opt.separate_backbones:
        if (opt.model != "longlive" or not opt.hot or opt.linear or opt.native_light or
                not methods.issubset({"online", "sxm", "default", "lightforcing"})):
            args.error("--separate-backbones takes 5B --hot online, sxm, default and/or lightforcing")
        opt.shared = True
    # 14B uses identical projections for sxm and default. The new pooling
    # and Risk kernels can both be selected per run without a second model.
    paired14 = (opt.model == "causvid" and len(methods) > 1
                and methods <= {"online", "sxm", "default"})
    switch_square = paired14 and "online" in methods
    if paired14:
        os.environ["TRANSFER_SQUARE"] = "1"
    if methods & tuned_methods:
        if opt.linear or (not opt.separate_backbones and not paired14 and len(opt.hot) != 1):
            args.error("use sxm/default alone, with --separate-backbones, or with online on 14B")
        opt.shared = True
    if opt.native_light:
        if opt.shared or opt.linear or opt.hot != ["lightforcing"] or opt.profile or opt.with_profile:
            args.error("--native-light requires --hot lightforcing alone, without shared or profile flags")
        # RMSNorm and some KV kernels are installed at model construction.
        apply_transfer({})
    if opt.hot_pairs and not opt.hot:
        args.error("--hot-pairs requires --hot")
    if opt.hot and "stream_torch" in opt.hot and not opt.linear:
        args.error("stream_torch is the paired control for --linear")
    name = opt.model
    if opt.linear:
        opt.shared = True
        os.environ["TRANSFER_LINEAR"] = "1"
    if opt.shared:
        keys = ("STREAM_KV5", "TEXT_KV5") if name == "longlive" else ("STREAM_KV14", "DIRECT_QKV14")
        for key in ("BACKBONE_RMS", "BACKBONE_ROPE", "ROW_RMS", "BLOCK_NORM", *keys):
            os.environ["TRANSFER_" + key] = "1"
    dest = opt.out.resolve() / name
    dest.mkdir(exist_ok=True, parents=True)
    ids = [p["i"] for p in json.loads((RUN / "prompts.json").read_text()) if p["kind"] == "long"][:2]
    cases = [(ids[0], 701), (ids[1], 702), (ids[0], 702), (ids[1], 701)]
    if opt.hot and not opt.hot_pairs:
        ids = [7]
        cases = [(7, 701)]
    elif opt.hot_pairs:
        cases = sorted(cases, key=lambda case: (ids.index(case[0]), case[1]))

    def embedding(i):
        return TextEmbedding(HIST / "embeddings" / f"long_{i}.pt")

    device = torch.cuda.get_device_properties(0)
    meta = dict(
        model=name,
        gpu=device.name,
        uuid=str(device.uuid),
        torch=torch.__version__,
        pid=os.getpid(),
        switches={k: v for k, v in os.environ.items() if k.startswith("TRANSFER_")},
    )
    print("BUILD", meta, flush=True)
    backbones = {}
    separate = opt.separate_backbones or opt.hot in (["sxm"], ["default"])
    for path in (opt.hot if separate else ["shared"]):
        switches = meta["switches"].copy()
        if path == "lightforcing":
            switches.clear()
        if path == "default":
            switches.update(default_switches(name == "longlive"))
        elif path == "sxm":
            switches.update(sxm_switches(name == "longlive"))
        apply_transfer(switches)
        backbones[path] = (switches, setup(name, embedding(ids[0])))
    _, (pipe, generate, (f, c, h, w), rt) = next(iter(backbones.values()))
    # Interleave the original linears and tuned plans without reloading
    # weights, changing the attention path or branching inside each GEMM.
    projections = []
    if switch_square or (opt.hot and "stream_torch" in opt.hot):
        projections = [(m, m.forward) for m in pipe.generator.modules()
                       if getattr(m, "transfer_linear", False)]
        assert projections
    chunks = math.ceil((480 + 3) / (4 * f))
    meta.update(
        chunks=chunks,
        layers=sorted(rt.layers),
        current_share=rt.current_share,
        fraction=rt.budget_fraction,
        frame_tokens=h * w // 4,
        requested_frames=480,
    )
    print("READY", name, chunks, rt.layers, rt.current_share, rt.budget_fraction, flush=True)

    def run(i, seed, method, phase, position, n=chunks):
        native_light = opt.native_light or (opt.separate_backbones and method == "lightforcing")
        switches, (pipe, generate, _, rt) = backbones[method if separate else "shared"]
        if separate:
            apply_transfer(switches)
        record = dest / f"{phase}_{i}_{seed}_{method}.json"
        if phase == "timed" and record.exists():
            prior = json.loads(record.read_text())
            assert prior["uuid"] == meta["uuid"]
            assert prior.get("native_light", False) == native_light, "use separate output directories"
            return
        rt.reset()
        if opt.hot:
            if projections:
                tuned = method in ("sxm", "default") if switch_square else method != "stream_torch"
                for module, forward in projections:
                    module.transfer_linear = tuned
                    module.forward = forward if tuned else forward.native
                os.environ["TRANSFER_SQUARE" if switch_square else "TRANSFER_LINEAR"] = str(int(tuned))
            hot_switches({"stream_torch": "stream", "sxm": "online"}.get(method, method), name == "longlive")
        if name == "longlive":
            pipe.kv_cache_pos = pipe.crossattn_cache_pos = pipe.crossattn_cache_neg = None
        else:
            pipe.kv_cache1 = pipe.crossattn_cache = None
        pipe.text_encoder = embedding(i).cuda().bfloat16()
        torch.cuda.empty_cache()
        if method == "dense":
            ctx = nullcontext()
        elif method in ("lightforcing", "forcingkv"):
            ctx = baseline(method, name, pipe, f, h * w // 4, chunks, "long")
        else:
            ctx = capture_dense(pipe.generator, None, (), (), (), rt)
        instruments = nullcontext()
        if phase == "profile":
            from long_profile import WindowTrace

            instruments = WindowTrace(pipe, rt, "dense" if method == "dense" else "ours")
        elif phase.startswith("warm") and (not opt.hot or opt.shared or opt.native_light):
            from long_profile import KernelCounts

            instruments = KernelCounts()
        torch.manual_seed(seed)
        noise = torch.randn(1, n * f, c, h, w, device="cuda", dtype=torch.bfloat16)
        noise_sha = checksum(noise.cpu())
        print("START", time.strftime("%F %T"), name, phase, i, seed, method, flush=True)
        with instruments as trace, ctx:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            wall_time = time.time()
            start = time.perf_counter()
            z = generate(noise, n)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        z = z.cpu()
        assert z.shape == noise.shape and torch.isfinite(z).all(), z.shape
        result = dict(
            **meta,
            prompt=i,
            seed=seed,
            method=method,
            phase=phase,
            position=position,
            start_unix=wall_time,
            generation_seconds=seconds,
            peak_gib=peak,
            noise_sha256=noise_sha,
            shape=list(z.shape),
            latent_sha256=checksum(z),
        )
        if separate:
            result["resident_backbones"] = list(backbones)
        if opt.hot:
            result.update(chunks=n, switches={k: v for k, v in os.environ.items() if k.startswith("TRANSFER_")})
        if native_light:
            result["native_light"] = True
            assert not any(v == "1" for v in result["switches"].values())
            if phase.startswith("warm"):
                assert not trace.calls, trace.calls
        if phase == "profile":
            result.update(trace.report())
        elif phase.startswith("warm") and (not opt.hot or opt.shared or opt.native_light):
            result["fused_invocations"] = trace.calls
        elif phase == "timed":
            torch.save(z, record.with_suffix(".pt"))
        record.write_text(json.dumps(result, indent=2))
        print(
            "DONE",
            time.strftime("%F %T"),
            record.name,
            round(seconds, 4),
            "peak GiB",
            round(peak, 2),
            flush=True,
        )

    if opt.hot:
        for j, method in enumerate(opt.hot):
            n = 3 if method == "dense" and not opt.shared else 5 if name == "longlive" else 8
            # LightForcing's TOP is constexpr and changes with the schedule.
            run(*cases[0], method, "warm", j, chunks if method == "lightforcing" else n)
        if not opt.profile:
            for index, case in enumerate(cases):
                # Balance both prompt and seed across method positions.
                order = opt.hot[::-1] if index in (1, 2) else opt.hot
                for j, method in enumerate(order):
                    run(*case, method, "timed", j)
        if opt.profile or opt.with_profile:
            for j, method in enumerate(opt.hot):
                if method not in ("lightforcing", "forcingkv"):
                    run(*cases[0], method, "profile", j)
    elif opt.profile:
        for method in ("ours", "dense"):
            run(*cases[0], method, "warm_profile", 0)
            run(*cases[0], method, "profile", 0)
    else:
        for j, method in enumerate(ORDER):
            run(*cases[0], method, "warm", j)
        for pair, order in zip(cases, SCHEDULE):
            for j, index in enumerate(order):
                run(*pair, ORDER[index], "timed", j)
        if opt.with_profile:
            for method in ("ours", "dense"):
                run(*cases[0], method, "profile", 0)


if __name__ == "__main__":
    main()
