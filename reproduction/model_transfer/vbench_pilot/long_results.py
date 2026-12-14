"""Pair the 2x2 long-run timings and reduce the independent window traces."""

from collections import Counter
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, stdev

METHODS = ("dense", "ours", "lightforcing", "forcingkv")
STAGES = ("history", "current", "join", "risk", "reader", "values", "pack", "main", "retry")


def load(path):
    return json.loads(path.read_text())


def check_gpu(row, log):
    """Cross-check against local nvidia-smi pmon, if recorded."""
    if not log.exists():
        return None
    start = row["start_unix"]
    end = start + row["generation_seconds"]
    samples, other = 0, 0
    for line in log.read_text().splitlines():
        a = line.split()
        if len(a) < 8 or not a[0].isdigit() or not a[3].isdigit():
            continue
        t = datetime.strptime(a[0] + a[1], "%Y%m%d%H:%M:%S").timestamp()
        if start <= t <= end:
            if int(a[3]) == row["pid"]:
                samples += 1
            elif a[5].isdigit() and int(a[5]):
                other += 1
    return dict(samples=samples, other_active=other)


def pair(folder):
    rows = [load(p) for p in folder.glob("timed_*.json")]
    assert len(rows) == 16
    assert len({row["uuid"] for row in rows}) == 1
    cases = sorted({(r["prompt"], r["seed"]) for r in rows})
    assert cases == [(i, s) for i in sorted({x[0] for x in cases}) for s in (701, 702)]
    trials = []
    for i, seed in cases:
        by_method = {r["method"]: r for r in rows if r["prompt"] == i and r["seed"] == seed}
        assert len({r["noise_sha256"] for r in by_method.values()}) == 1
        assert {r["position"] for r in by_method.values()} == set(range(4))
        trial = dict(prompt=i, seed=seed)
        for method in METHODS:
            r = by_method[method]
            trial[method] = r["generation_seconds"]
            trial["gpu_" + method] = check_gpu(r, folder.parent / (folder.name + ".pmon"))
        trials.append(trial)
    avg = {m: mean(r[m] for r in trials) for m in METHODS}
    metrics = {}
    for method in METHODS:
        values = [t[method] for t in trials]
        metrics[method] = dict(
            mean_s=avg[method],
            sd_s=stdev(values),
            speedup=avg["dense"] / avg[method],
            faster_than_dense=sum(t[method] < t["dense"] for t in trials),
            gap_ours_s=avg["ours"] - avg[method],
            ours_faster=sum(t["ours"] < t[method] for t in trials),
        )
    return dict(gpu=rows[0]["gpu"], uuid=rows[0]["uuid"], pairs=trials, methods=metrics)


def totals(dense, sparse, keys):
    sec, calls = Counter(), Counter()
    retried, tiles, dense_flop, sparse_flop, ideal = 0, 0, 0, 0, 0
    for c in keys:
        d, s = dense[c], sparse[c]
        assert (d["kv"], d["steps"]) == (s["kv"], s["steps"])
        n = d["calls"]["dense"]
        assert n == s["calls"]["sparse"]
        sec.update(d["seconds"])
        sec.update(s["seconds"])
        calls.update(d["calls"])
        calls.update(s["calls"])
        retried += s["retried_tiles"]
        tiles += s["tiles"]
        dense_flop += s["dense_flop"] * n
        sparse_flop += s["sparse_flop"] * n
        ideal += d["seconds"]["dense"] * s["sparse_flop"] / s["dense_flop"]
    sec["other"] = sec["sparse"] - sum(sec[s] for s in STAGES)
    sec["core_with_retry"] = sec["main"] + sec["retry"]
    sec["aux"] = sec["sparse"] - sec["core_with_retry"]
    return dict(
        chunks=len(keys),
        seconds=sec,
        calls=calls,
        retried_tiles=retried,
        tiles=tiles,
        dense_TF=dense_flop / 1e12,
        sparse_TF=sparse_flop / 1e12,
        ideal_core_s=ideal,
        theoretical_speed=sec["dense"] / ideal,
        main_retry_speed=sec["dense"] / sec["core_with_retry"],
        sparse_speed=sec["dense"] / sec["sparse"],
        core_efficiency=ideal / sec["core_with_retry"],
        saved_fraction=(sec["dense"] - sec["sparse"]) / (sec["dense"] - ideal),
    )


def profile(folder, report):
    by_method = {}
    check, usage = {}, {}
    for method in ("dense", "ours"):
        (path,) = folder.glob(f"profile_*_{method}.json")
        r = load(path)
        trial = load(folder / f"timed_{r['prompt']}_{r['seed']}_{method}.json")
        assert r["uuid"] == report["uuid"] and r["noise_sha256"] == trial["noise_sha256"]
        check[method] = r["latent_sha256"] == trial["latent_sha256"]
        log = folder.parent / (folder.name + "_profile.pmon")
        usage[method] = check_gpu(r, log if log.exists() else folder.parent / (folder.name + ".pmon"))
        by_method[method] = r["by_chunk"]
    dense, sparse = by_method["dense"], by_method["ours"]
    assert set(dense) == set(sparse) == set(map(str, range(2, r["chunks"])))
    windows = sorted({s["kv"] for s in sparse.values()})
    groups = {}
    for n in windows:
        keys = [k for k, v in sparse.items() if v["kv"] == n]
        item = totals(dense, sparse, keys)
        ref = sparse[keys[0]]
        groups[n] = dict(**item, pages=ref["pages"], exact=ref["exact"])
    overall = totals(dense, sparse, list(dense))
    sec = overall["seconds"]
    avg = {k: v["mean_s"] for k, v in report["methods"].items()}
    ideal_saving = sec["dense"] - overall["ideal_core_s"]
    return dict(
        same_latent=check,
        gpu_audit=usage,
        by_kv=groups,
        full_kv=max(windows),
        all=overall,
        ideal_end_s=avg["dense"] - ideal_saving,
        saved_fraction_end=(avg["dense"] - avg["ours"]) / ideal_saving,
        aux_zero_s=avg["ours"] - sec["aux"],
        aux_cut_fraction={k: (avg["ours"] - avg[k]) / sec["aux"] for k in ("lightforcing", "forcingkv")},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    opt = ap.parse_args()
    folder = opt.folder
    report = pair(folder)
    if len(list(folder.glob("profile_*.json"))) == 2:
        report["profile"] = profile(folder, report)
    (folder / "analysis.json").write_text(json.dumps(report, indent=2))
    with (folder / "paired.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "seed", *METHODS], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["pairs"])
    for m, row in report["methods"].items():
        print(m, round(row["mean_s"], 3), round(row["speedup"], 3), row["faster_than_dense"])
    if "profile" in report:
        p = report["profile"]
        print("matching latent hashes", p["same_latent"])
        print("full seconds", p["by_kv"][p["full_kv"]]["seconds"])
        print("all seconds", p["all"]["seconds"])


if __name__ == "__main__":
    main()
