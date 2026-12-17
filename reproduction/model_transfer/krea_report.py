"""Join checked Krea VBench results and count paired wins at the prompt level."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

LABELS = {
    "subject_consistency": "主体一致性",
    "background_consistency": "背景一致性",
    "motion_smoothness": "运动平滑度",
    "imaging_quality": "成像质量",
    "aesthetic_quality": "美学质量",
    "dynamic_degree": "动态程度",
    "overall_consistency": "视频与提示词整体一致性",
    "temporal_flickering": "抗时间闪烁",
    "object_class": "物体类别",
    "multiple_objects": "多物体",
    "human_action": "人物动作",
    "color": "颜色",
    "spatial_relationship": "空间关系",
    "scene": "场景",
    "appearance_style": "外观风格",
    "temporal_style": "时序风格",
    "chunk_discontinuity": "分块不连续度",
}
NAMES = dict(
    dense="Dense", ours="Intersection", lightforcing="LightForcing", forcingkv="Forcing-KV"
)


def by_video(folder, method):
    values = defaultdict(list)
    for item in json.loads((folder / "result.json").read_text())[1]:
        p = Path(item["video_path"])
        name = p.parent.name if p.parent.parent.name == "split_clip" else p.stem
        values[name.replace(method + "-", "")].append(float(item["video_results"]))
    return {key: mean(v) for key, v in values.items()}


def report(root):
    cols = [label + (" ↓" if d == "chunk_discontinuity" else " ↑") for d, label in LABELS.items()]
    table = [["模型", "时长", "方法", *cols]]
    notes = [
        "# Krea Realtime 14B · VBench 子集",
        "",
        "四种方法使用相同的提示词、seed 701、18 帧历史和 Krea 原生五步去噪。Intersection 为本次独立标定的 Ours。短片时序风格将 637 替换为同组的 618。每个维度只在该维度的共同样本上计算。运动量与稳定性建议分开解读。",
        "",
    ]
    for kind, duration in (("short", "5 秒"), ("long", "30 秒")):
        csv_path = root / f"{kind}_quality.csv"
        if not csv_path.exists():
            continue
        with csv_path.open() as f:
            data = {r["method"]: r for r in csv.DictReader(f)}
        for m, label in NAMES.items():
            table.append(
                ["Krea Realtime 14B", duration, label, *[data[m].get(d, "") for d in LABELS]]
            )
        notes.extend(
            [
                f"## {duration}",
                "",
                "最后两列依次列出 Ours 与对应基线逐视频比较的胜、平、负条数。分块不连续度仅使用官方汇总。",
                "",
                "| 维度 | Dense | Ours | LightForcing | Forcing-KV | 对 LightForcing | 对 Forcing-KV |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d, label in LABELS.items():
            if d not in data["ours"]:
                continue
            scores = [float(data[m][d]) for m in NAMES]
            lower = d == "chunk_discontinuity"
            best = (min if lower else max)(scores)
            row = [label + (" ↓" if lower else " ↑")]
            row += [f"**{v:.3f}**" if v == best else f"{v:.3f}" for v in scores]
            if lower:
                row += ["—", "—"]
            else:
                per = {m: by_video(root / "scores" / "krea" / kind / m / d, m) for m in NAMES}
                for m in ("lightforcing", "forcingkv"):
                    assert per["ours"].keys() == per[m].keys()
                    delta = [v - per[m][key] for key, v in per["ours"].items()]
                    row.append(
                        "/".join(
                            map(
                                str,
                                (
                                    sum(x > 0 for x in delta),
                                    delta.count(0),
                                    sum(x < 0 for x in delta),
                                ),
                            )
                        )
                    )
            notes.append("| " + " | ".join(row) + " |")
        notes.append("")
    with (root / "main.csv").open("w", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(table)
    (root / "quality.zh.md").write_text("\n".join(notes))
