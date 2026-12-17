"""Krea v3 paired VBench ranks. Old Ours is a reference column, not a competitor."""

import csv
from pathlib import Path
from krea_report import LABELS, by_video

RUN = Path(__file__).resolve().parents[2] / "artifacts/model_transfer/krea/history18"
OLD = RUN / "vbench"
DEST = RUN / "refine_v3/vbench"
HEAD = [
    "时长",
    "维度",
    "视频数",
    "Dense",
    "Ours 旧",
    "Ours 新",
    "LightForcing",
    "Forcing-KV",
    "新−旧",
    "稀疏排名",
    "含 Dense 排名",
    "新对旧胜/平/负",
]


def report():
    rows = []
    for kind in ["short", "long"]:
        table = DEST / f"scores/krea/{kind}_ours.csv"
        if not table.is_file():
            continue
        ref = {r["method"]: r for r in csv.DictReader((OLD / f"{kind}_quality.csv").open())}
        curr = {r["dimension"]: r for r in csv.DictReader(table.open())}
        for dim, label in LABELS.items():
            if dim not in curr:
                continue
            r = curr[dim]
            n = int(r["valid"])
            assert n == int(r["expected"]) and n > 0
            d, o, lite, kv = [
                float(ref[m][dim]) for m in ("dense", "ours", "lightforcing", "forcingkv")
            ]
            new = float(r["score"])
            sign = -1 if dim == "chunk_discontinuity" else 1

            def rank(others):
                return 1 + sum((x - new) * sign > 1e-9 for x in others)

            record = "—"
            if sign > 0:
                a, b = [
                    by_video(root / "scores/krea" / kind / "ours" / dim, "ours")
                    for root in (OLD, DEST)
                ]
                assert a.keys() == b.keys() and len(b) == n
                wins = sum(b[i] > a[i] + 1e-9 for i in a)
                losses = sum(b[i] < a[i] - 1e-9 for i in a)
                record = f"{wins}/{n - wins - losses}/{losses}"
            rows.append(
                [
                    "5s" if kind == "short" else "30s",
                    label + (" ↑" if sign > 0 else " ↓"),
                    n,
                    d,
                    o,
                    new,
                    lite,
                    kv,
                    new - o,
                    rank([lite, kv]),
                    rank([lite, kv, d]),
                    record,
                ]
            )
    assert rows
    with (DEST / "rankings.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(rows)
    lines = [
        "# Krea Realtime 14B · 新候选质量排名",
        "",
        "seed 701，使用原始子集、相同 18+3 窗口及评分器。旧版 Ours 仅供配对，稀疏排名对照 LightForcing、Forcing-KV。按未舍入分数排名，平分共享名次。分块不连续度越低越好。",
        "",
    ]
    for kind in ("5s", "30s"):
        sub = [r for r in rows if r[0] == kind]
        if not sub:
            continue
        lines.extend(
            [
                f"## {kind} · 已评分 {len(sub)} 项，稀疏第一或并列第一 {sum(r[9] == 1 for r in sub)} 项",
                "",
                "| " + " | ".join(HEAD[1:]) + " |",
                "|" + "---|" * (len(HEAD) - 1),
            ]
        )
        for r in sub:
            lines.append(
                "| "
                + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r[1:])
                + " |"
            )
        lines.append("")
    (DEST / "rankings.zh.md").write_text("\n".join(lines))
    print("reported", len(rows))
    return rows


if __name__ == "__main__":
    r = report()
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for kind in ("5s", "30s"):
        sub = [row for row in r if row[0] == kind]
        if not sub:
            continue
        sheet = wb.create_sheet(kind)
        sheet.append(HEAD)
        for row in sub:
            sheet.append(row)
        for i, row in enumerate(sheet.rows, 1):
            sheet.row_dimensions[i].height = 25
            for j, c in enumerate(row, 1):
                c.font = Font(
                    name="Microsoft YaHei",
                    bold=i == 1 or j == 6,
                    color="FFFFFF" if i == 1 else "12304B",
                )
                color = (
                    "12465D"
                    if i == 1
                    else "B2EAD4"
                    if j in (6, 10) and sub[i - 2][9] == 1
                    else "EFF5FA"
                    if i % 2 == 0
                    else "FFFFFF"
                )
                c.fill = PatternFill("solid", fgColor=color)
                c.alignment = Alignment(horizontal="center", vertical="center")
                if isinstance(c.value, float):
                    c.number_format = "0.0000"
        sheet.freeze_panes = "C2"
        for i, w in enumerate([10, 36, 12, 14, 15, 15, 19, 16, 14, 14, 20, 22], 1):
            sheet.column_dimensions[get_column_letter(i)].width = w
    wb.save(DEST / "Krea14B_VBench.xlsx")
