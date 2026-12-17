"""Per-video, per-interval details behind Krea rankings, run after the score queue."""

import csv
import json
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from krea_rank import OLD, DEST, LABELS, by_video

SOURCES = [(OLD, "dense"), (OLD, "ours"), (DEST, "ours"), (OLD, "lightforcing"), (OLD, "forcingkv")]
HEADERS = ["Dense", "Ours 旧", "Ours 新", "LightForcing", "Forcing-KV", "新−旧", "新−Forcing-KV"]


def scores(kind, dim):
    return [(root / "scores/krea" / kind / method / dim, method) for root, method in SOURCES]


def details():
    rows = []
    for kind, dims in [
        ("short", ["color", "spatial_relationship", "appearance_style", "temporal_style"]),
        ("long", ["aesthetic_quality", "overall_consistency"]),
    ]:
        for dim in dims:
            data = [by_video(folder, m) for folder, m in scores(kind, dim)]
            assert all(a.keys() == data[0].keys() for a in data)
            for name in sorted(data[0]):
                v = [table[name] * 100 for table in data]
                rows.append(
                    [
                        "5s" if kind == "short" else "30s",
                        LABELS[dim],
                        name,
                        *v,
                        v[2] - v[1],
                        v[2] - v[4],
                    ]
                )
    return rows


def intervals():
    out = []
    for dim in ("aesthetic_quality", "overall_consistency", "dynamic_degree"):
        data = []
        for folder, method in scores("long", dim):
            obs = json.loads((folder / "result.json").read_text())[1]
            values = {}
            for item in obs:
                path = Path(item["video_path"])
                name = path.parent.name.removeprefix(method + "-")
                idx = int(path.stem.rsplit("_", 1)[1])
                values[(name, idx)] = item["video_results"] * 100
            assert len(values) == 195
            data.append(values)
        assert all(a.keys() == data[0].keys() for a in data)
        for a, b in [(0, 5), (5, 10), (10, 15)]:
            avgs = [mean(v for (name, i), v in t.items() if a <= i < b) for t in data]
            row = [LABELS[dim], f"{a * 2}–{b * 2} s", *avgs, avgs[2] - avgs[1], avgs[2] - avgs[4]]
            print(row[0], row[1], *[round(x, 4) for x in row[2:]])
            out.append(row)
    return out


def add(wb, name, header, rows):
    if name in wb:
        del wb[name]
    tab = wb.create_sheet(name)
    tab.append(header)
    for row in rows:
        tab.append(row)
    for i, row in enumerate(tab.rows, 1):
        tab.row_dimensions[i].height = 24
        for j, c in enumerate(row, 1):
            c.font = Font(
                name="Microsoft YaHei",
                bold=i == 1 or header[j - 1] == "Ours 新",
                color="FFFFFF" if i == 1 else "12304B",
            )
            c.fill = PatternFill(
                "solid", fgColor="12465D" if i == 1 else "EFF5FA" if i % 2 == 0 else "FFFFFF"
            )
            c.alignment = Alignment(horizontal="center", vertical="center")
            if isinstance(c.value, float):
                c.number_format = "0.0000"
    for j, h in enumerate(header, 1):
        tab.column_dimensions[get_column_letter(j)].width = 34 if h == "维度" else 21
    tab.freeze_panes = "C2"
    tab.auto_filter.ref = tab.dimensions


def main():
    table = list(csv.DictReader((DEST / "rankings.csv").open(encoding="utf-8-sig")))
    assert len(table) == 24
    path = DEST / "Krea14B_VBench.xlsx"
    wb = load_workbook(path)
    summary = []
    for kind in ["5s", "30s"]:
        items = [x for x in table if x["时长"] == kind]
        for version in ["Ours 旧", "Ours 新"]:
            stat = [0] * 4
            for row in items:
                sign = 1 if "↑" in row["维度"] else -1
                x = sign * float(row[version])
                others = [sign * float(row[k]) for k in ("LightForcing", "Forcing-KV")]
                rank = 1 + sum(y > x + 1e-9 for y in others)
                stat[0 if rank == 1 and x > max(others) + 1e-9 else rank] += 1
            print(kind, version, stat)
            summary.append([kind, version, *stat, sum(stat[:2]), len(items)])
    add(
        wb,
        "排名汇总",
        ["时长", "方法", "单独第一", "并列第一", "第二", "第三", "第一含并列", "维度数"],
        summary,
    )
    add(wb, "长片分时段", ["维度", "时段", *HEADERS], intervals())
    add(wb, "六项逐视频", ["时长", "维度", "任务 ID", *HEADERS], details())
    wb.save(path)
    print("verified", [(s.title, s.max_row) for s in load_workbook(path, read_only=True)])


if __name__ == "__main__":
    main()
