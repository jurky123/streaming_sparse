"""Verify the archived Krea modules or generate latents with the scored policy."""

import argparse
import hashlib
import json
from pathlib import Path
import torch

WEIGHTS = Path(__file__).resolve().parent / "weights/krea"


def read(name):
    return json.loads((WEIGHTS / name).read_text())


def verify():
    from step_fit import fit

    lines = (WEIGHTS / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    frozen = read("refine_v3/frozen.json")
    plan = read("calibration_v2/plan.json")
    assert frozen["selected"] == "control" and not any(frozen["flags"].values())
    assert frozen["scope"] == plan["scopes"]["swap"]
    assert frozen["share"] == read("quota.json")["current_share"] == 20 / 49
    for prefix in ("", "refine_v3/"):
        inputs = [WEIGHTS / "replays.json"]
        if prefix:
            inputs.extend(
                WEIGHTS / prefix / f"{name}_replay.json" for name in ("city_walk", "bird_flight")
            )
        spec = fit(inputs, 5)
        recorded = read(prefix + "policy.json")
        assert spec["special_heads"] == recorded["special_heads"]
        for step, saved in zip(spec["steps"], recorded["steps"], strict=True):
            for part, ref in zip(step, saved, strict=True):
                torch.testing.assert_close(
                    torch.tensor(part, dtype=torch.float64),
                    torch.tensor(ref, dtype=torch.float64),
                    atol=1e-11,
                    rtol=1e-9,
                )
        for name in [f"layer{i}" for i in range(1, 40)] + ["reader"]:
            rec = torch.load(
                WEIGHTS / prefix / "modules" / (name + ".pt"), weights_only=True, map_location="cpu"
            )
            if name == "reader":
                assert set(rec) == {"reader", "phi"}
            else:
                assert rec["theta"].shape == (40, 4) and rec["B"].shape == (40, 128, 16)
                assert rec["summary"]["pool_k"].shape == (40, 4, 128)
            for item in rec.values():
                for t in item.values() if isinstance(item, dict) else (item,):
                    assert torch.isfinite(t).all(), (prefix, name)
    print("Verified", len(lines), "checksums, 80 module files and both five-step scorers")
    print("Active layers by step", frozen["scope"])


def load_scored():
    # Initialize upstream Krea before importing the local attention implementation.
    from krea_calibrate import setup
    from krea_closed import Policy

    runner, rt = setup(WEIGHTS)
    plan = read("calibration_v2/plan.json")
    return runner, Policy(rt, plan, "swap_selected", rt.scorer, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", type=Path, help="Wan prompt embedding [1,512,4096]")
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--chunks", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify()
    if args.embedding:
        if not args.output or args.output.exists():
            parser.error("provide a new latent file with --output")
        with torch.inference_mode():
            runner, policy = load_scored()
            z = runner.run(args.embedding, args.seed, args.chunks, rt=policy, mode="exact")
            torch.save(z, args.output)
            print(args.output, z.shape)
