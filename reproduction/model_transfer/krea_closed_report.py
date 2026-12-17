"""Pair the two Krea holdouts without pooling frames across videos."""

import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[2] / "artifacts/model_transfer/krea/history18/calibration_v2"


def summarize():
    all_rows = {}
    for path in sorted((OUT / "closed").glob("*.json")):
        row = json.loads(path.read_text())
        scores = {"latent": row["latent"], "roll_latent": row["roll_latent"]}
        for segment in ("all", "prefix80", "sparse", "roll"):
            scores.update({f"{segment}_{k}": v for k, v in row[segment].items()})
        all_rows.setdefault(row["arm"], {})[row["name"]] = scores
    assert len(all_rows) in (7, 8) and all(
        set(d) == {"snow_ski", "reef_fish"} for d in all_rows.values()
    )
    fields = list(all_rows["original"]["snow_ski"])
    with (OUT / "closed.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(["method", "case", *fields, "delta_lpips_vs_original"])
        for arm, cases in all_rows.items():
            delta = []
            for name, scores in cases.items():
                delta.append(scores["all_lpips"] - all_rows["original"][name]["all_lpips"])
                w.writerow([arm, name, *(scores[f] for f in fields), delta[-1]])
            avg = {f: mean(s[f] for s in cases.values()) for f in fields}
            w.writerow([arm, "mean", *avg.values(), mean(delta)])
            print(
                arm,
                *(round(cases[n]["all_lpips"], 5) for n in ("snow_ski", "reef_fish")),
                *(
                    round(avg[x], 5)
                    for x in ("all_lpips", "all_psnr", "latent", "sparse_lpips", "roll_lpips")
                ),
                "change",
                round(mean(delta), 5),
            )


if __name__ == "__main__":
    summarize()
