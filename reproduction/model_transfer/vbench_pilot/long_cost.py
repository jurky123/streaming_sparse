"""Matrix work only, summed over each model's 480-frame run, including dense prefixes."""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from manifest import ASSETS, CODE

sys.path.insert(0, str(CODE.parent))
from baselines import Light, ForcingKV
from paging import PageLayout


def budget(name):
    five = name == "longlive"
    frame, f, heads, depth, capacity = (880, 8, 24, 30, 4) if five else (1560, 3, 40, 40, 7)
    nq = frame * f
    chunks = math.ceil((480 + 3) / (4 * f))
    spec = json.loads(
        (
            ASSETS
            / "correction_joint85"
            / name
            / ("validated_candidate.json" if five else "policy.json")
        ).read_text()
    )
    forwards = len(spec["steps"]) + 1
    lf = Light(f, frame, chunks, "long", None)
    fkv = ForcingKV(name, f, frame, None)
    dynamic = sum(len(dyn) for _, dyn in fkv.groups.values())
    layer_heads = heads * depth
    work = Counter()
    rows = []
    for chunk in range(chunks):
        nk = nq * min(chunk + 1, capacity)
        dense = 4 * nq * nk * 128 * layer_heads
        ours = forcingkv = light = dense
        top = 0
        if chunk >= 1:
            # Static heads read the sink + previous frame + current. Dynamic reads
            # start one chunk after the first eligible clean write at chunk 2.
            forcingkv = 4 * nq * 128 * frame * ((f + 2) * layer_heads + (dynamic if chunk >= 3 else 0))
            blocks = min(lf.window, nk // frame) * math.ceil(frame / 64)
            top = max(1, int((1 - lf.ratios[chunk]) * blocks))
            light = 4 * math.ceil(nq / 64) * 64 * top * 64 * 128 * layer_heads
        if chunk >= 2:
            layout = PageLayout(frame, nk - frame - nq, nq)
            exact = layout.pages[0] + sum(layout.slots(spec["budget_fraction"], spec["current_share"]))
            per_head = (
                math.ceil(nq / 64)
                * 64
                * (6 * 64 * exact * 128 + 32 * math.ceil(sum(layout.pages) / 16) * (6 * 128 + 6 * 16))
            )
            ours = dense // depth + (depth - 1) * heads * per_head
        tf = {
            m: x * forwards / 1e12
            for m, x in dict(dense=dense, ours=ours, lightforcing=light, forcingkv=forcingkv).items()
        }
        work.update(tf)
        rows.append(dict(chunk=chunk, kv=nk, light_top=top, tflop=tf))
    return dict(
        model=name,
        dynamic=dynamic,
        profiled_heads=(depth - 1) * heads,
        forwards_per_chunk=forwards,
        tflop=work,
        ratio={k: work["dense"] / v for k, v in work.items()},
        by_chunk=rows,
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    for name in ("longlive", "causvid"):
        result = budget(name)
        (out / f"{name}_cost.json").write_text(json.dumps(result, indent=2))
        print(name, result["tflop"], result["ratio"])
