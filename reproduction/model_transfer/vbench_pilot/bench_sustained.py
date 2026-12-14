"""Modelled full-window load: repeat a real block interleaved with a saved sparse attention.
The output is for numerical checking only. The two stages have independent frozen inputs.
"""

import time
from collections import defaultdict
from statistics import median

import torch

import multihead
import transfer_linear
from bench_hot import inputs
from long_benchmark import hot_switches, setup_target


def prepare(block, targets):
    # Include all six square matrices and the expansion/compression matrices.
    sa, ca = block.self_attn, block.cross_attn
    layers = (sa.q, sa.k, sa.v, sa.o, ca.q, ca.o, block.ffn[0], block.ffn[2])
    b = (21, 20, 11, 0, 0)
    a = (6, 20, 11, 1, 0)
    d = (21, 24, 9, 0, 0)
    funcs = []
    for i, layer in enumerate(layers):
        old = layer.forward.native
        choices = {"shared": old, "linear": layer.forward}
        for key, plan in [("other", a), ("tile", d if targets == 7040 else b)]:
            layer.forward = old
            transfer_linear.install_linear(layer, targets, plan)
            choices[key] = layer.forward
        funcs.append(choices)

    def select(control):
        for i, (item, opts) in enumerate(zip(layers, funcs)):
            # square, up and down.
            choice = control[0 if i < 6 else i - 5]
            item.forward = opts[choice]
            item.transfer_linear = choice != "shared"

    return select


def compare(name, block, functions):
    five = name == "longlive"
    frame = 880 if five else 1560
    rt = setup_target(name, frame)
    rt.reuse_history = not five
    hot_switches("ranked")
    block_idx = 4 if five else 7
    q, k, v, layout = inputs(name, frame, "forest_run_113", block_idx, 1)

    def sparse():
        return multihead.attention(rt, q, k, v, 1, block_idx, "0", layout)

    for _ in range(4):
        sparse()
    target = 7040 if five else 4680
    programs = {
        "shared": ["shared"] * 3,
        "linear": ["linear"] * 3,
        "square": ["linear", "shared", "shared"],
        "ffn": ["shared", "linear", "linear"],
        "other": ["other"] * 3,
        "tile": ["tile", "linear", "linear"],
    }
    data = dict(
        samples_per_round=10,
        iterations=45 if five else 35,
        model=name,
        programs=programs,
        chunk=block_idx,
        stage="non-corrected layer 1 attention plus isolated layer 7 block",
        samples=[],
        diff={},
    )
    select = prepare(block, target)
    f = functions["linear"]
    select(programs["shared"])
    ref = f()
    modes = []
    for key, control in programs.items():
        select(control)
        try:
            y = f()
        except RuntimeError as err:
            print(key, "failed", str(err)[:101])
            continue
        dd = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
        data["diff"][key] = dd
        if not dd:
            modes.append(key)
    print(name, "warm", modes, data["diff"], time.strftime("%T"))
    assert "shared" in modes and "linear" in modes

    # Fixed number of GPU launches per repeat; synchronize only at sample boundaries.
    def batch(count):
        first, last = [torch.cuda.Event(enable_timing=True) for _ in (0, 1)]
        first.record()
        for _ in range(count):
            f()
            sparse()
        last.record()
        last.synchronize()
        return first.elapsed_time(last) / count

    select(programs["shared"])
    count = data["iterations"]
    for _ in range(16):
        batch(count)
    t = defaultdict(list)
    for run, seq in enumerate([modes, modes[::-1]]):
        for key in seq:
            select(programs[key])
            started = time.time()
            before = [batch(count) for _ in range(5)]
            start = time.time()
            samples = [batch(count) for _ in range(10)]
            end = time.time()
            t[key].extend(samples)
            data["samples"].append(
                dict(
                    round=run,
                    key=key,
                    warmup=before,
                    ms=samples,
                    started=started,
                    t0=start,
                    t1=end,
                )
            )
            print(name, run, key, round(median(samples), 4), time.strftime("%T"))
    data["medians"] = {k: median(v) for k, v in t.items()}
    print(name, data["medians"])
    select(programs["linear"])
    return data
