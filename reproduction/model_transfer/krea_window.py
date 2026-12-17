"""Krea history-window diagnostics. Keep the original pilot weights fixed for timings."""

import json
import time
from collections import Counter
from unittest.mock import patch

import torch
import krea as k


@torch.inference_mode()
def measure():
    from transfer_preset import install_default

    if torch.cuda.mem_get_info()[0] < 75000 * 2**20:
        raise SystemExit("GPU busy")
    install_default(False)
    runner = k.Runner(k.generator(), 18)
    from wan.modules import causal_model
    from attention import TargetAttention

    pilot = k.ROOT / "pilot"
    rt = TargetAttention(pilot / "modules", k.FRAME, k.DEPTH)
    rt.current_share = json.loads((pilot / "quota.json").read_text())["current_share"]
    k.enable_swap(rt, pilot)
    assert getattr(rt, "flex_quota", "0") == "0"
    # Reuse the same 21 source latents to exercise the first eviction, with a fixed prompt.
    source = torch.load(pilot / "city_walk_722_7/dense.pt", weights_only=True, map_location="cuda")
    text = torch.load(
        k.REPO / "profiling/clean_forward/embeddings/city_walk.pt",
        weights_only=True,
        map_location="cuda",
    )
    runner.cond = dict(prompt_embeds=text.bfloat16().contiguous())
    runner.chunk = 7
    runner.records = None
    rng = torch.Generator(device="cuda").manual_seed(722)
    noise = torch.randn(5, 3, 16, 60, 104, device="cuda", dtype=torch.bfloat16, generator=rng)
    pool = [torch.cuda.Event(enable_timing=True) for _ in range(1000)]
    for event in pool:
        event.record()
    trace = []

    def timed(q, key, value):
        if runner.layer == 0:
            return runner.attention(q, key, value)
        tag = "clean" if runner.step == "clean" else "denoise"
        start, end = pool[2 * len(trace) : 2 * len(trace) + 2]
        start.record()
        y = runner.attention(q, key, value)
        end.record()
        trace.append((tag, key.size(1), start, end))
        return y

    def one(history, sparse, record):
        runner.context_blocks = history // 3
        runner.rt = rt if sparse else None
        runner.calls = Counter()
        runner.cross = [dict(is_init=False) for _ in runner.kv]
        rt.reset()
        trace.clear()
        context = k.clean_context(source.split(3, dim=1), history)
        assert torch.equal(context[:, :1], source[:, :1])
        assert torch.equal(context[:, 1:], source[:, -(history - 1) :])
        with patch.object(causal_model, "attention", timed if record else runner.attention):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for pos, block in enumerate(context.split(3, dim=1)):
                runner.predict(block, "clean", pos)
            x = noise[:1]
            for i in range(5):
                pred = runner.predict(x, str(i))
                if i < 4:
                    next_t = runner.times[i + 1] * torch.ones(3, device="cuda", dtype=torch.long)
                    x = runner.gen.scheduler.add_noise(pred[0], noise[i + 1], next_t)[None]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        assert torch.isfinite(pred).all()
        assert all(row["local_end_index"] == (history + 3) * k.FRAME for row in runner.kv)
        if sparse:
            assert runner.calls["clean"] == runner.context_blocks * 39
            assert sum(runner.calls.values()) == (5 + runner.context_blocks) * 39
        totals = Counter()
        for tag, nk, a, b in trace:
            totals[tag] += a.elapsed_time(b)
        print(history, sparse, "warm" if not record else "timed", elapsed, totals, flush=True)
        return dict(seconds=elapsed, attention_ms=totals, sparse_calls=runner.calls)

    results = {}
    for history in (3, 18):
        one(history, False, False)
        one(history, True, False)
        results[history] = {name: one(history, name == "ours", True) for name in ("dense", "ours")}
        (k.ROOT / "window_timing.json").write_text(json.dumps(results, indent=2))


def mixed_work(nq, nk):
    from math import ceil
    from paging import PageLayout

    layout = PageLayout(k.FRAME, nk - k.FRAME - nq, nq)
    exact = layout.pages[0] + sum(layout.slots(0.1, 2 / 3))
    return (
        64
        * ceil(nq / 64)
        * (6 * 64 * exact * 128 + 32 * ceil(sum(layout.pages) / 16) * (6 * 128 + 6 * 16))
    )


def theory(history, chunks):
    """Use the padded, high/low-product convention in vbench_pilot/long_cost.py."""

    d, heads, ffn, depth = 5120, 40, 13824, k.DEPTH
    work = Counter()
    # One cached text K/V projection per layer when starting a new video.
    if chunks is not None:
        work["shared"] += 4 * 512 * d * d * depth
    for chunk in range(chunks) if chunks is not None else [7]:
        past = min(chunk, history // 3)
        for kind, pos, count in [("denoise", past, 5)] + [("clean", i, 1) for i in range(past)]:
            nk = k.BLOCK * (pos + 1)
            prefix = k.FRAME if kind == "clean" and pos == 0 else 0
            nq = k.BLOCK - prefix
            dense = 4 * k.BLOCK * nk * 128
            sparse = dense
            if chunk >= 2:
                sparse = 4 * prefix * nk * 128 + mixed_work(nq, nk)
            work[kind + "_dense"] += count * heads * depth * dense
            work[kind + "_ours"] += count * heads * (dense + (depth - 1) * sparse)
            # Self QKVO, cross QO + attention against cached text, FFN up/down.
            work["shared"] += count * depth * k.BLOCK * (12 * d * d + 4 * 512 * d + 4 * d * ffn)
            work[kind + "_calls"] += count
    dense = work["clean_dense"] + work["denoise_dense"]
    ours = work["clean_ours"] + work["denoise_ours"]
    return dict(
        history=history,
        chunks=chunks,
        denoise_calls=work["denoise_calls"],
        clean_calls=work["clean_calls"],
        dense_TF=dense / 1e12,
        ours_TF=ours / 1e12,
        denoise=work["denoise_dense"] / work["denoise_ours"],
        clean=work["clean_dense"] / work["clean_ours"],
        attention=dense / ours,
        shared_TF=work["shared"] / 1e12,
        transformer=(dense + work["shared"]) / (ours + work["shared"]),
        kernel=4
        * k.BLOCK
        * (history + 3)
        * k.FRAME
        * 128
        / mixed_work(k.BLOCK, (history + 3) * k.FRAME),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    if parser.parse_args().measure:
        measure()
    else:
        print(json.dumps([theory(h, c) for h in (3, 18) for c in (None, 7, 41)], indent=2))
