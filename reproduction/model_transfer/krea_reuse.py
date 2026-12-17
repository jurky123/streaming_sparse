"""Bounded paired Krea KV study, target-only profiles, and 18-frame calibration."""

import json
import sys
from pathlib import Path

import torch
import krea as k

HERE = Path(__file__).resolve().parent
RUN = k.ROOT / "history18"
STUDY = RUN / "reuse"


def save(name, value):
    tmp = name.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(name)


def teacher(runner, prompt, seed, mode, chunks, records=None, profile=False):
    dest = STUDY / f"{prompt}_{mode}"
    if dest.with_suffix(".json").exists():
        return torch.load(dest.with_suffix(".pt"), weights_only=True)
    frames = {}

    def observe(layer, q, keys):
        row = ((layer * 13 + 5) % 73) * 64
        probes = q[0, row : row + 64].transpose(0, 1).float()
        mass = []
        for a, b in zip(probes.split(4), keys[0].transpose(0, 1).split(4)):
            logits = (a @ b.float().transpose(1, 2)) / 128**0.5
            mass.append(
                logits.softmax(-1).unflatten(-1, (-1, k.FRAME)).sum(-1).sum(1, keepdim=True)
            )
        frames[layer] = torch.cat(mass).cpu()

    runner.observe = observe if profile else None
    y = runner.run(prompt, seed, chunks, records=records, mode=mode)
    runner.observe = None
    if profile:
        assert len(frames) == 39
        torch.save(frames, STUDY / f"{prompt}_mass.pt")
    torch.save(y, dest.with_suffix(".pt"))
    save(dest.with_suffix(".json"), runner.timings)
    return y


def heads():
    sys.path.insert(0, str(HERE / "vbench_pilot"))
    from profile_heads import upstream

    samples = [
        torch.load(STUDY / f"{p}_mass.pt", weights_only=True)
        for p in ("forest_run", "kitchen_cook")
    ]
    scores = {}
    for layer in range(1, 40):
        for h, x in enumerate(samples[0][layer] + samples[1][layer]):
            scores[layer, h] = upstream.compute_attn_score(x, 4, 1)
    spec = upstream.build_head_config(scores)
    spec.update(
        num_layers=40,
        unused_dense_layer=0,
        calibration=dict(
            prompts=["forest_run_113", "kitchen_cook_557"],
            step=0,
            chunk=7,
            query_rows_per_prompt=64,
            threshold=0.8,
            skip_first=1,
            last_frames=4,
        ),
    )
    save(RUN / "krea_heads.json", spec)
    print("Forcing-KV dynamic heads", sum(len(x["dynamic_head"]) for x in spec["layers"]))


def main():
    from transfer_preset import install_default

    if torch.cuda.mem_get_info()[0] < 75000 * 2**20:
        raise SystemExit("GPU busy")
    install_default(False)
    STUDY.mkdir(parents=True, exist_ok=True)
    records = RUN / "records"
    records.mkdir(exist_ok=True)
    runner = k.Runner(k.generator(), 18)
    ref = teacher(runner, "forest_run", 113, "full", 9, records=records, profile=True)
    alt = teacher(runner, "forest_run", 113, "incremental", 9)
    result = dict(
        equal_before_roll=torch.equal(ref[:, :21], alt[:, :21]),
        mse_per_chunk=(ref.float() - alt.float()).square().reshape(9, -1).mean(1).tolist(),
    )
    save(STUDY / "paired.json", result)
    print("reuse", result)
    assert result["equal_before_roll"]
    teacher(runner, "kitchen_cook", 557, "exact", 8, profile=True)
    heads()
    if not (RUN / "modules/reader.pt").exists():
        k.fit_modules_krea(RUN)
    from attention import TargetAttention

    rt = TargetAttention(RUN / "modules", k.FRAME, k.DEPTH)
    spec = RUN / "quota.json"
    rt.current_share = (json.loads(spec.read_text()) if spec.exists() else k.quota(rt, RUN, 18))[
        "current_share"
    ]
    if not (RUN / "matched_replay.json").exists():
        k.fit_swap(runner, rt, RUN, reference=ref)
        save(
            RUN / "matched_replay.json",
            dict(noise_chunks=9, equal_dense_prefix=True, calibration_chunk=6),
        )
    print("calibrated")


if __name__ == "__main__":
    main()
