"""Replay a transfer block on common inputs, excluding only self-attention math."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import BASE
from teacher import configure_cross_attention
from transfer_pointwise import install_rms, native_rope14
from transfer_backbone import install
from transfer_preset import default_switches, sxm_switches
from long_profile import KernelCounts


def model_pair(five, layer, linear=False, sxm=False, default=False):
    from accelerate import init_empty_weights

    sys.path.insert(0, str(BASE / ("LongLive/LongLive2.0" if five else "CausVid-Plus")))
    if five:
        from wan_5b.modules import causal_model as module

        configure_cross_attention("wan_5b.modules.model", module.__name__)
        filename, prefix = "LongLive-2.0-5B/verified.pt", f"model.blocks.{layer}."
        args = (3072, 14336, 24, 32, 1)
    else:
        from causvid.models.wan import causal_model as module

        configure_cross_attention(
            "causvid.models.wan.wan_base.modules.model", module.__name__
        )
        filename, prefix = "CausVid-Plus-14B/causal_model.pt", f"blocks.{layer}."
        args = ("t2v_cross_attn", 5120, 13824, 40)
    weights = torch.load(
        BASE / filename, mmap=True, weights_only=True, map_location="cpu"
    )
    if five:
        weights = weights["generator"]
    state = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    blocks = {}
    paths = ("shared", "linear") if linear else ("old", "shared")
    if default:
        paths = ("sxm", "default")
    elif sxm:
        paths = ("shared", "sxm")
    for name in paths:
        with init_empty_weights():
            block = module.CausalWanAttentionBlock(*args, cross_attn_norm=True)
        block.load_state_dict(state, assign=True)
        flags = {
            "TRANSFER_ROW_RMS": str(int(name != "old")),
            "TRANSFER_LINEAR": str(int(name == "linear")),
        }
        if name != "old":
            flags.update(
                TRANSFER_BLOCK_NORM="1",
                TRANSFER_STREAM_KV5="1",
                TRANSFER_DIRECT_QKV14="1",
                TRANSFER_TEXT_KV5="1",
            )
        if name == "sxm":
            flags.update(sxm_switches(five))
        elif name == "default":
            flags.update(default_switches(five))
        with patch.dict(os.environ, flags):
            install_rms(SimpleNamespace(model=block))
            if name != "old":
                install(SimpleNamespace(model=SimpleNamespace(blocks=[block])), five)
        blocks[name] = block.to(device="cuda", dtype=torch.bfloat16).eval()
    return module, blocks


def measure(functions):
    times = {name: [] for name in functions}
    for r in range(12):
        for name in list(functions) if r % 2 == 0 else list(functions)[::-1]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            functions[name]()
            end.record()
            end.synchronize()
            if r >= 3:
                times[name].append(start.elapsed_time(end))
    return {key: median(vals) for key, vals in times.items()}


@torch.inference_mode()
def run(name, layer=7, linear=False, sustained=False, sxm=False, default=False):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    five = name == "longlive"
    module, blocks = model_pair(five, layer, linear, sxm, default)
    control, trial = blocks
    grid, heads, window = ((8, 22, 40), 24, 28160) if five else ((3, 30, 52), 40, 32760)
    f, h, w = grid
    n, d = f * h * w, heads * 128
    torch.manual_seed(701)

    def rand(*shape):
        return torch.randn((1, *shape), device="cuda", dtype=torch.bfloat16)

    x, context, e = rand(n, d), rand(512, d), rand(f, 6, d)
    initial = {k: rand(window, heads, 128) for k in ("k", "v")}
    freqs = torch.cat(
        [module.rope_params(1024, size) for size in (44, 42, 42)], dim=1
    ).cuda()
    kwargs = dict(
        e=e,
        context=context,
        context_lens=None,
        block_mask=None,
        freqs=freqs,
        grid_sizes=torch.tensor([grid]),
        seq_lens=torch.tensor([n]),
    )
    if five:
        module._CURRENT_GRID_META.update(
            h=h,
            w=w,
            num_new_frames=f,
            frame_seqlen=h * w,
            pinned_start=-1,
            pinned_len=0,
            local_end_index=window,
        )
        kwargs.update(current_start=window, cache_start=window, use_relative_rope=True)
    else:
        kwargs.update(kv_start=window - n, kv_end=window, rope_start=window)
    device = torch.cuda.get_device_properties(0)
    data = dict(
        model=name,
        layer=layer,
        gpu=device.name,
        uuid=str(device.uuid),
        seed=701,
        calls={},
    )
    captured = {}

    def record(q, k, v):
        captured.update(q=q, k=k, v=v)
        return q

    caches = {key: {k: v.clone() for k, v in initial.items()} for key in blocks}
    cross = {key: dict(is_init=False) for key in blocks}
    for cache in caches.values():
        if five:
            for key in ("global_end_index", "local_end_index"):
                cache[key] = torch.tensor([window], device="cuda")

    def apply(key):
        cache = caches[key]
        out = blocks[key](x, **kwargs, kv_cache=cache, crossattn_cache=cross[key])
        if five:
            out, update = out
            module.CausalWanModel._apply_cache_updates(None, [cache], [(0, update)])
        return out

    if not five:
        module.causal_rope_apply = native_rope14(module.causal_rope_apply)
    with patch.object(module, "attention", record):
        for kind in ("roll", "repeat") if five else ("full",):
            if five:
                module._CURRENT_GRID_META["global_end_index"] = (
                    window if kind == "roll" else window + n
                )
            results = {}
            for key in blocks:
                with KernelCounts() as counts:
                    out = apply(key)
                results[key] = dict(
                    captured,
                    output=out,
                    **{f"cache_{t}": caches[key][t] for t in ("k", "v")},
                )
            diff = {
                k: int(
                    (a.view(torch.int16) != results[trial][k].view(torch.int16)).sum()
                )
                for k, a in results[control].items()
            }
            with patch.object(module, "attention", lambda q, k, v: q):
                functions = {key: (lambda key=key: apply(key)) for key in blocks}
                if sustained and kind != "roll":
                    from bench_sustained import compare

                    data["sustained"] = compare(name, blocks[trial], functions)
                    ms = data["sustained"]["medians"]
                else:
                    ms = measure(functions)
            row = dict(diff=diff, ms=ms, invocations=dict(counts.calls))
            print(name, kind, row, flush=True)
            data["calls"][kind] = row
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("longlive", "causvid"))
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Compare shared backbone with and without cuBLASLt tuning.",
    )
    parser.add_argument(
        "--sustained",
        action="store_true",
        help="Compare linear plans in sustained bursts, interleaving a captured sparse call.",
    )
    parser.add_argument("--sxm", action="store_true", help="Compare shared and the SXM4-specific backbone.")
    parser.add_argument("--default", action="store_true", help="Compare sxm with the current A100 default.")
    args = parser.parse_args()
    if args.default and (args.sxm or args.linear or args.sustained):
        parser.error("use --default alone")
    if args.sxm and (args.linear or args.sustained):
        parser.error("select --sxm alone for the complete SXM4 preset")
    data = run(args.model, linear=args.linear or args.sustained, sustained=args.sustained, sxm=args.sxm, default=args.default)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    assert not any(
        count for trial in data["calls"].values() for count in trial["diff"].values()
    )
