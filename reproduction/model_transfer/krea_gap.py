"""Use saved per-video and per-segment scores to locate Krea quality gaps."""

from pathlib import Path
from statistics import mean
import json
import csv
from krea_report import by_video

RUN = Path(__file__).resolve().parents[2] / "artifacts/model_transfer/krea/history18"
OUT = RUN / "calibration_v2"
SHORT = ["color", "spatial_relationship", "appearance_style", "temporal_style"]
LONG = ["aesthetic_quality", "overall_consistency"]
METHODS = ["dense", "ours", "lightforcing", "forcingkv"]


def gaps():
    OUT.mkdir(exist_ok=True)
    with (OUT / "gaps.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["kind", "dimension", "sample_or_interval", *METHODS])
        for kind, dims in [("short", SHORT), ("long", LONG)]:
            for d in dims:
                root = RUN / "vbench/scores/krea" / kind
                scores = [by_video(root / m / d, m) for m in METHODS]
                assert all(s.keys() == scores[0].keys() for s in scores)
                for i in sorted(scores[0]):
                    values = [s[i] * 100 for s in scores]
                    w.writerow([kind, d, i, *values])
                    if kind == "short":
                        print(d, i, *map(lambda x: round(x, 3), values))
                if kind == "long":
                    for a, b in [(0, 2), (2, 5), (5, 10), (10, 15)]:
                        values = []
                        for m in METHODS:
                            items = json.loads((root / m / d / "result.json").read_text())[1]
                            subset = [
                                item["video_results"]
                                for item in items
                                if a <= int(Path(item["video_path"]).stem.split("_")[-1]) < b
                            ]
                            assert len(subset) == 13 * (b - a)
                            values.append(mean(subset) * 100)
                        w.writerow([kind, d, f"{2 * a}-{2 * b}s", *values])
                        print(d, 2 * a, 2 * b, *map(lambda x: round(x, 3), values))


if __name__ == "__main__":
    gaps()
