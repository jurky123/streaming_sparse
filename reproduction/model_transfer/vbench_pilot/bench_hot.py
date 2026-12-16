"""Check full attention, selected pages and retry flags on the saved transfer inputs."""

import argparse
from copy import copy
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from manifest import ASSETS
from long_benchmark import HOT_STAGES, hot_switches, setup_target
import graph_reader
import multihead
import packed
import packed_retry
from paging import PageLayout


def inputs(name, frame, case, chunk, layer, step="0"):
    root = ASSETS
    stem = f"chunk{chunk}_step{step}"

    def load(file):
        return torch.load(file, map_location="cpu", mmap=True, weights_only=True)

    if layer == 1:
        path = root / "kernel_inputs_dec07" / name / case
        full = load(path / (stem + ".pt"))
        kv = full if "k" in full else load(path / (stem + "_layer1.pt"))
        q = full["q"].cuda()
    else:
        # Other layer captures only contain one Q64 tile and the full original K,V.
        kv = load(root / name / case / (stem + f"_layer{layer}.pt"))
        n = kv["current_tokens"]
        q = kv["q"].cuda().repeat(1, math.ceil(n / kv["q"].size(1)), 1, 1)[:, :n].contiguous()
    k, v = kv["k"].cuda(), kv["v"].cuda()
    return q, k, v, PageLayout(frame, k.size(1) - q.size(1) - frame, q.size(1))


def capture(call, method):
    values = {}
    select, correct, prepare = (
        multihead.select,
        graph_reader.graph_correct,
        packed.prepare,
    )

    def initial(*a, **kw):
        result = select(*a, **kw)
        values["initial_ids"] = result[0].clone()
        values["risk"] = result[1].clone()
        return result

    def final(*a, **kw):
        result = correct(*a, **kw)
        values["corrected_ids"] = result.clone()
        return result

    def kernel(*a, **kw):
        invoke = prepare(*a, **kw)

        def run():
            out, flags = invoke()
            values["retry_flags"] = flags.clone()
            return out, flags

        return run

    with (
        patch.object(multihead, "select", initial),
        patch.object(graph_reader, "graph_correct", final),
        patch.object(packed, "prepare", kernel),
    ):
        values["output"] = call(method).clone()
    return values


def check_all_retries(call):
    """Force both kernels on every Q64, including layers with no natural fallback."""
    online = packed_retry.online
    result = {}

    def check(flags, *args):
        out, heads, tiles, pages, count = args[-5:]
        forced = torch.ones_like(flags)
        ref = torch.empty_like(out)
        packed_retry.retry[(tiles * 2, heads)](
            forced, *args[:-5], ref, heads, tiles, pages, count, 32, num_warps=4, num_stages=2
        )
        online(forced, *args)
        differences = (ref.view(torch.int16) != out.view(torch.int16)).sum()
        result.update(active=int(flags.sum()), elements=out.numel(), differences=int(differences))

    with patch.object(packed_retry, "online", check):
        call("online")
    assert result and result["differences"] == 0, result
    return result


def compare(call, methods):
    ref = capture(call, methods[0])
    result = {}
    for method in methods[1:]:
        test = capture(call, method)
        assert ref.keys() == test.keys()
        result[method] = {}
        for key, x in ref.items():
            y = test[key]
            if x.is_floating_point():
                dtype = torch.int16 if x.element_size() == 2 else torch.int32
                x, y = x.view(dtype), y.view(dtype)
            result[method][key] = int((x != y).sum())
    return result


def measure(call, methods):
    samples = {method: [] for method in methods}
    for i in range(12):
        for key in methods if i % 2 == 0 else methods[::-1]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(2):
                call(key)
            end.record()
            end.synchronize()
            if i >= 3:
                samples[key].append(start.elapsed_time(end) / 2)
    return {key: median(x) for key, x in samples.items()}


def measure_chunk(states, data, chunk, layer):
    """All native steps and clean. Charge history setup once per trial."""
    methods = list(states)
    samples = {key: [] for key in methods}
    for state in states.values():
        state.reset()

    def invoke(key, step):
        q, k, v, layout = data[step]
        return multihead.attention(states[key], q, k, v, layer, chunk, step, layout)

    def capture_step(method):
        hot_switches(method, states[method].frame == 880)
        return invoke(method, step)

    differences = {}
    for step in data:
        differences[step] = compare(capture_step, methods)
    for i in range(12):
        for key in methods if i % 2 == 0 else methods[::-1]:
            hot_switches(key, states[key].frame == 880)
            state = states[key]
            # Keep the warmed CUDA graph. Only this chunk is present in the fixture.
            state.history.clear()
            state.page_packs.clear()
            state._encoded_pages.clear()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for step in data:
                invoke(key, step)
            end.record()
            end.synchronize()
            if i >= 3:
                samples[key].append(start.elapsed_time(end))
    return dict(differences=differences, samples_ms=samples,
                median_ms={key: median(v) for key, v in samples.items()})


@torch.inference_mode()
def benchmark(name, case, methods=None, cycle=False, all_retries=False):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    five = name == "longlive"
    frame, last = (880, 4) if five else (1560, 7)
    rt = setup_target(name, frame)
    # The very first tail summary can capture a graph before any other GEMM.
    torch.cuda.current_blas_handle()
    rt.reuse_history = not five
    positions = [(2, 1), (last, 1), (last, 7)]
    if methods is None:
        # Preserve the original five-way benchmark when no pair is requested.
        methods = ["old", "new", "optimized", "tuned", "fast"]
        positions.insert(1, (2, 7))
    else:
        # Include a layer with precision retries in the targeted comparison.
        positions.append((last, 29 if five else 38))
    states = {method: copy(rt) for method in methods}
    for state in states.values():
        state.history, state.page_packs = {}, {}
    out = {}
    if not five:
        positions.append((last, 3))
    for chunk, layer in positions:
        q, k, v, layout = inputs(name, frame, case, chunk, layer)

        def run(method):
            hot_switches(method, five)
            return multihead.attention(
                states[method], q, k, v, layer, chunk, "0", layout
            )

        record = dict(
            first=compare(run, methods),
            repeat=compare(run, methods),
            warm_ms=measure(run, methods),
            pages=layout.pages,
            full_q=layer == 1,
            corrected=layer in rt.layers,
        )
        if all_retries:
            record["forced_retry"] = check_all_retries(run)
        if cycle and chunk == last:
            data = {"0": (q, k, v, layout)}
            for step in [str(i) for i in range(1, 4 if five else 9)] + ["clean"]:
                data[step] = inputs(name, frame, case, chunk, layer, step)
            record["cycle"] = measure_chunk(states, data, chunk, layer)
            del data
        print(name, chunk, layer, record, flush=True)
        out[f"chunk{chunk}_layer{layer}"] = record
        for state in states.values():
            state.reset()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("longlive", "causvid"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", default="forest_run_113")
    parser.add_argument("--cycle", action="store_true",
                        help="Replay the entire captured full-window chunk, including clean.")
    parser.add_argument("--hot", nargs=2, choices=("old", *HOT_STAGES, "default"),
                        help="baseline and candidate for a paired local replay")
    parser.add_argument("--all-retries", action="store_true",
                        help="Also check the online fallback against Triton on every Q64 outside timing.")
    args = parser.parse_args()
    if args.all_retries and "online" not in (args.hot or []):
        parser.error("--all-retries needs online in --hot")
    device = torch.cuda.get_device_properties(0)
    result = dict(
        model=args.model,
        case=args.case,
        gpu=device.name,
        uuid=str(device.uuid),
        torch=torch.__version__,
        records=benchmark(args.model, args.case, args.hot, args.cycle, args.all_retries),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.model + "_modules.json")
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
