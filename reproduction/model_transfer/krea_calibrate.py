"""Krea 18+3 diagnostic calibration. All outputs are separate from the 701 evaluation."""

import time
import torch
import krea as k
from krea_reuse import RUN

OUT = RUN / "calibration_v2"
GRID = (12, 16, 20, 24, 28, 32)
CASES = (("city_walk", 722), ("bird_flight", 919), ("snow_ski", 919))
FIELDS = ["energy", *[f"q{i}" for i in GRID], "swap", "reader", "unit_risk", "zero_pool"]


def setup(folder=RUN):
    from transfer_preset import install_default

    if torch.cuda.mem_get_info()[0] < 75000 * 2**20:
        raise SystemExit("GPU busy")
    install_default(False)
    runner = k.Runner(k.generator(), 18)
    from attention import TargetAttention

    rt = TargetAttention(folder / "modules", k.FRAME, k.DEPTH)
    k.enable_swap(rt, folder)
    rt.current_share = 20 / 49
    assert getattr(rt, "flex_quota", "0") == "0" and rt.multihead
    return runner, rt


def reader_only():
    from attention import Swap

    # The Reader proposal only exists for positive predicted improvement.
    # Score 0.5 for that proposal (incl. duplicates) and -0.5 otherwise.
    w = torch.zeros(11, device="cuda")
    w[3], w[-1] = 1.0, -0.5
    return Swap([(torch.zeros(10, device="cuda"), torch.ones(10, device="cuda"), w)] * 5)


@torch.inference_mode()
def profile(runner, rt):
    original = rt.scorer
    reader = reader_only()
    from copy import deepcopy

    mean = {}
    for layer, (m, theta, b) in rt.parameters.items():
        z = deepcopy(m)
        for key in ("pool_feature", "pool_k", "pool_v"):
            getattr(z, key).zero_()
        mean[layer] = (z, theta, b)
    all_layers = set(rt.parameters)
    for name, seed in CASES:
        dest = OUT / (name + ".pt")
        if dest.exists():
            continue
        print("local", name)
        rt.reset()
        rows = []

        def compare(q, keys, v, layer, chunk, step, pos):
            dense = k.dense(q, keys, v)
            clean = step == "clean"
            if (
                not layer
                or (clean and (chunk != 7 or pos == 0))
                or (not clean and chunk not in (2, 6, 7))
            ):
                return dense
            version = -pos - 1 if clean else chunk

            def run():
                return rt(q, keys, v, layer, version, step)

            def error(out):
                return (out.float() - dense.float()).square().sum((0, 1, 3))

            measures = [dense.float().square().sum((0, 1, 3))]
            rt.layers = set()
            for quota in GRID:
                rt.current_share = quota / 49
                measures.append(error(run()))
            rt.current_share = 20 / 49
            if clean:
                measures.extend([measures[3], measures[3]])
            else:
                rt.layers = all_layers
                rt.scorer = original
                measures.append(error(run()))
                rt.scorer = reader
                measures.append(error(run()))
                rt.scorer = original
                rt.layers = set()
            old = rt.parameters[layer]
            rt.parameters[layer] = (old[0], torch.ones_like(old[1]), old[2])
            measures.append(error(run()))
            stored = rt.history.pop(layer)
            rt.parameters[layer] = mean[layer]
            measures.append(error(run()))
            rt.history[layer] = stored
            rt.parameters[layer] = old
            rows.append(((chunk, pos, step, layer), torch.stack(measures)))
            return dense

        runner.baseline = compare
        start = time.monotonic()
        latents = runner.run(name, seed, 8, mode="exact")
        numbers = torch.stack([x[1] for x in rows]).cpu()
        assert torch.isfinite(numbers).all() and len(rows) == 20 * 39
        torch.save(
            dict(keys=[x[0] for x in rows], fields=FIELDS, values=numbers, latents=latents), dest
        )
        print(name, "saved", numbers.shape, time.monotonic() - start)
    runner.baseline = None
    rt.scorer = original
    rt.reset()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    profile(*setup())
