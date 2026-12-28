"""Zero-dependency OOXML (.xlsx) exporter for AlohaMini-Bench (benchmark2pro).

Produces a clean, monochrome 3-sheet workbook (`题卡`, `实验记录`, `结果汇总`) with
live Excel formulas using only Python stdlib (`zipfile` + XML), so it works in every
AlohaMini environment without requiring openpyxl.
"""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

from .dataset_metrics import load_builtin_demo_refs
from .scoring import EpisodeScore, disambiguate_model_labels
from .suite import BENCHMARK2PRO_CARDS, TASKS, BenchmarkCard


def _col_letter(col_idx: int) -> str:
    result = []
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result.append(chr(65 + rem))
    return "".join(reversed(result))


def _cell_ref(row: int, col: int) -> str:
    return f"{_col_letter(col)}{row}"


def _xml_cell(row: int, col: int, value, *, style: int = 0) -> str:
    ref = _cell_ref(row, col)
    s_attr = f' s="{style}"' if style else ""
    if value is None or value == "":
        return f'<c r="{ref}"{s_attr}/>'
    if isinstance(value, bool):
        return f'<c r="{ref}"{s_attr} t="b"><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"{s_attr}><v>{value}</v></c>'
    text = str(value)
    if text.startswith("="):
        return f'<c r="{ref}"{s_attr}><f>{escape(text[1:])}</f></c>'
    return f'<c r="{ref}"{s_attr} t="inlineStr"><is><t>{escape(text)}</t></is></c>'


def _build_sheet_xml(
    rows: list[list[tuple[object, int]]],
    *,
    col_widths: Sequence[float],
    merges: Sequence[str] = (),
    freeze_cell: str | None = None,
) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
    ]
    if freeze_cell:
        # Parse e.g. "A2" or "E2"
        col_part = "".join(ch for ch in freeze_cell if ch.isalpha())
        row_part = int("".join(ch for ch in freeze_cell if ch.isdigit()))
        x_split = 0
        for ch in col_part:
            x_split = x_split * 26 + (ord(ch.upper()) - 64)
        x_split = max(0, x_split - 1)
        y_split = max(0, row_part - 1)
        parts.append(
            '<sheetViews><sheetView workbookViewId="0">'
            f'<pane xSplit="{x_split}" ySplit="{y_split}" topLeftCell="{freeze_cell}" '
            'activePane="bottomRight" state="frozen"/>'
            "</sheetView></sheetViews>"
        )
    parts.append("<cols>")
    for idx, width in enumerate(col_widths, start=1):
        parts.append(f'<col min="{idx}" max="{idx}" width="{width:.1f}" customWidth="1"/>')
    parts.append("</cols><sheetData>")
    for r_idx, row in enumerate(rows, start=1):
        cells_xml = "".join(
            _xml_cell(r_idx, c_idx, val, style=st) for c_idx, (val, st) in enumerate(row, start=1)
        )
        parts.append(f'<row r="{r_idx}">{cells_xml}</row>')
    parts.append("</sheetData>")
    if merges:
        parts.append(f'<mergeCells count="{len(merges)}">')
        for m in merges:
            parts.append(f'<mergeCell ref="{m}"/>')
        parts.append("</mergeCells>")
    parts.append("</worksheet>")
    return "".join(parts)


# Style IDs in xl/styles.xml:
# 0: body centered, thin border
# 1: header bold centered, gray fill #EFEFEF, medium top/bottom border
# 2: body left-aligned wrapped, thin border
# 3: subtotal bold centered, light fill #F7F7F7, thin border
# 4: subtotal bold left, light fill #F7F7F7, thin border
# 5: number 0.0 centered, thin border
# 6: number 0.00 centered, thin border
# 7: title bold left, no border
_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="0.0"/>
    <numFmt numFmtId="165" formatCode="0.00"/>
  </numFmts>
  <fonts count="3">
    <font><sz val="9.5"/><name val="Noto Sans CJK SC"/></font>
    <font><b/><sz val="10"/><name val="Noto Sans CJK SC"/></font>
    <font><b/><sz val="11"/><name val="Noto Sans CJK SC"/></font>
  </fonts>
  <fills count="4">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFEFEFEF"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF7F7F7"/></patternFill></fill>
  </fills>
  <borders count="3">
    <border><left/><right/><top/><bottom/></border>
    <border>
      <left style="thin"><color rgb="FF888888"/></left>
      <right style="thin"><color rgb="FF888888"/></right>
      <top style="thin"><color rgb="FF888888"/></top>
      <bottom style="thin"><color rgb="FF888888"/></bottom>
    </border>
    <border>
      <left style="thin"><color rgb="FF888888"/></left>
      <right style="thin"><color rgb="FF888888"/></right>
      <top style="medium"><color rgb="FF222222"/></top>
      <bottom style="medium"><color rgb="FF222222"/></bottom>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="8">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" applyAlignment="1" applyBorder="1">
      <alignment horizontal="center" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="2"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" applyAlignment="1" applyBorder="1">
      <alignment horizontal="left" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="164" fontId="1" fillId="3" borderId="1"
        applyFont="1" applyFill="1" applyBorder="1" applyNumberFormat="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="3" borderId="1"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="left" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="1"
        applyNumberFormat="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center"/>
    </xf>
    <xf numFmtId="165" fontId="0" fillId="0" borderId="1"
        applyNumberFormat="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center"/>
    </xf>
    <xf numFmtId="0" fontId="2" fillId="0" borderId="0" applyFont="1" applyAlignment="1">
      <alignment horizontal="left" vertical="center"/>
    </xf>
  </cellXfs>
</styleSheet>
"""


def write_summary_xlsx(
    records: Sequence[EpisodeScore],
    path: str | Path,
    *,
    cards: Sequence[BenchmarkCard] | None = None,
) -> Path:
    """Write a monochrome 3-sheet Excel workbook with live formulas (题卡 / 实验记录 / 结果汇总)."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    card_list = list(BENCHMARK2PRO_CARDS if cards is None else cards)
    refs = load_builtin_demo_refs()

    # ---------------- Sheet 1: 题卡 ----------------
    s1_headers = [
        "题卡编号",
        "任务",
        "能力维度",
        "难度档位",
        "变化轴",
        "仅语言模型",
        "目标件数 K",
        "专家均时 T_demo (s)",
        "示范路程 L_demo",
        "超时上限 H_max (s)",
        "桌面任务",
        "场景布置要求",
        "英文指令",
    ]
    s1_rows: list[list[tuple[object, int]]] = [[(h, 1) for h in s1_headers]]
    for card in card_list:
        spec = TASKS[card.task_id]
        ref = refs.get(card.task_id)
        l_demo_val = ref.median_l_demo if ref is not None else None
        s1_rows.append(
            [
                (card.card_id, 0),
                (card.task_id, 0),
                (spec.capability_zh, 0),
                (card.tier, 0),
                (card.perturbation_axis, 0),
                ("是" if card.language_only else "否", 0),
                (card.target_count, 0),
                (card.t_demo_s, 5),
                (l_demo_val if l_demo_val is not None else "", 6),
                (card.h_max_s, 5),
                ("是" if spec.desktop else "否", 0),
                (card.setup_zh, 2),
                (card.prompt, 2),
            ]
        )
    sheet1_xml = _build_sheet_xml(
        s1_rows,
        col_widths=[12, 7, 13, 9, 9, 10, 10, 14, 13, 14, 9, 44, 42],
        freeze_cell="A2",
    )

    # ---------------- Sheet 2: 实验记录 ----------------
    s2_headers = [
        "序号",
        "轮次",
        "模型",
        "题卡编号",
        "任务",
        "难度档位",
        "桌面任务",
        "目标件数 K",
        "T_demo (s)",
        "H_max (s)",
        "最高阶段 (S0-S4)",
        "2级安全事故 v_safe",
        "1级任务违约 v_dist",
        "实测用时 T_actual (s)",
        "实测路程 L_actual",
        "示范路程 L_demo",
        "完成件数 k",
        "T2 视觉清除率 r",
        "重试次数",
        "SR (0/1)",
        "时间效率 E_time",
        "路径效率 E_path",
        "Score (0-100)",
        "Prog (%)",
        "计时来源",
        "备注",
    ]
    s2_rows: list[list[tuple[object, int]]] = [[(h, 1) for h in s2_headers]]

    def _log_row_formulas(r: int) -> tuple[str, str, str, str, str]:
        f_sr = (
            f'=IF(K{r}="","",IF(OR(N(L{r})>0,N(M{r})>0),0,'
            f'IF(AND(E{r}="T2",R{r}<>"",OR(K{r}="S2",K{r}="S3",K{r}="S4")),'
            f'IF(R{r}>=0.85,1,0),IF(K{r}="S4",1,0))))'
        )
        f_etime = (
            f'=IF(T{r}="","",IF(T{r}=0,0,IF(N{r}="",0,MAX(0,MIN(1,(J{r}-N{r})/(J{r}-I{r}))))))'
        )
        f_epath = (
            f'=IF(T{r}="","",IF(T{r}=0,"",'
            f'IF(AND(O{r}<>"",P{r}<>"",O{r}>0,P{r}>0),MIN(1,P{r}/O{r}),"")))'
        )
        p_fail = (
            f'IF(AND(E{r}="T2",R{r}<>"",OR(K{r}="S2",K{r}="S3",K{r}="S4")),'
            f"MAX(25,MIN(55,60*R{r})),"
            f'IF(AND(H{r}>1,Q{r}<>"",OR(K{r}="S2",K{r}="S3",K{r}="S4")),'
            f"MIN(55,25+30*Q{r}/H{r}),"
            f'IF(K{r}="S4",55,IF(K{r}="S3",50,IF(K{r}="S2",25,IF(K{r}="S1",10,0))))))'
        )
        f_score = (
            f'=IF(K{r}="","",IF(N(L{r})>0,0,'
            f'IF(T{r}=1,ROUND(70+20*U{r}+IF(V{r}="",0,10*V{r}),1),'
            f"IF(N(M{r})>0,ROUND(MIN(35,MAX(0,{p_fail}-20*N(M{r}))),1),"
            f"ROUND({p_fail},1)))))"
        )
        f_prog = f'=IF(W{r}="","",IF(N(L{r})>0,0,IF(T{r}=1,100,W{r})))'
        return f_sr, f_etime, f_epath, f_score, f_prog

    # Populate all recorded rows first, then keep unrecorded rows for recorded models if needed.
    label_map = disambiguate_model_labels(records)
    models_seen = (
        sorted({label_map[(r.model_name, r.eval_id or "")] for r in records})
        if records
        else ["Model"]
    )
    row_idx = 2
    for seq, rec in enumerate(records, start=1):
        spec = TASKS[rec.task_id]
        f_sr, f_etime, f_epath, f_score, f_prog = _log_row_formulas(row_idx)
        s2_rows.append(
            [
                (seq, 0),
                (rec.round_index, 0),
                (label_map[(rec.model_name, rec.eval_id or "")], 0),
                (rec.card_id, 0),
                (rec.task_id, 0),
                (rec.tier, 0),
                ("是" if spec.desktop else "否", 0),
                (rec.total_items, 0),
                (rec.t_demo_s, 5),
                (rec.h_max_s, 5),
                (rec.stage, 0),
                (rec.safety_violation, 0),
                (rec.task_violations, 0),
                (rec.t_actual_s, 5),
                (rec.l_actual if rec.l_actual is not None else "", 6),
                (rec.l_demo if rec.l_demo is not None else "", 6),
                (rec.completed_items if rec.completed_items is not None else "", 0),
                (rec.clearance_ratio if rec.clearance_ratio is not None else "", 6),
                (rec.retries, 0),
                (f_sr, 0),
                (f_etime, 6),
                (f_epath, 6),
                (f_score, 5),
                (f_prog, 5),
                (rec.timing_source, 0),
                (rec.notes, 2),
            ]
        )
        row_idx += 1

    # Always reserve at least 1 row so Excel ranges are valid even when records is empty.
    if row_idx == 2:
        card0 = card_list[0]
        spec0 = TASKS[card0.task_id]
        ref0 = refs.get(card0.task_id)
        f_sr, f_etime, f_epath, f_score, f_prog = _log_row_formulas(2)
        s2_rows.append(
            [
                (1, 0),
                (1, 0),
                (models_seen[0], 0),
                (card0.card_id, 0),
                (card0.task_id, 0),
                (card0.tier, 0),
                ("是" if spec0.desktop else "否", 0),
                (card0.target_count, 0),
                (card0.t_demo_s, 5),
                (card0.h_max_s, 5),
                ("", 0),
                ("", 0),
                ("", 0),
                ("", 5),
                ("", 6),
                (ref0.median_l_demo if ref0 and ref0.median_l_demo is not None else "", 6),
                ("", 0),
                ("", 6),
                ("", 0),
                (f_sr, 0),
                (f_etime, 6),
                (f_epath, 6),
                (f_score, 5),
                (f_prog, 5),
                ("", 0),
                ("", 2),
            ]
        )
        row_idx = 3

    last_log_row = row_idx - 1
    sheet2_xml = _build_sheet_xml(
        s2_rows,
        col_widths=[
            6,
            6,
            12,
            11,
            6,
            8,
            8,
            9,
            9,
            9,
            13,
            12,
            12,
            13,
            12,
            12,
            9,
            12,
            8,
            8,
            11,
            11,
            11,
            9,
            14,
            22,
        ],
        freeze_cell="E2",
    )

    # ---------------- Sheet 3: 结果汇总 ----------------
    n_cols = 2 + 3 * len(models_seen)
    s3_rows: list[list[tuple[object, int]]] = []
    merges: list[str] = []

    def _pad(items: list[tuple[object, int]], fill_style: int = 0) -> list[tuple[object, int]]:
        return items + [("", fill_style)] * max(0, n_cols - len(items))

    s3_rows.append(
        _pad([("AlohaMini-Bench（benchmark2pro）评测结果汇总（由「实验记录」自动公式计算）", 7)], 0)
    )
    s3_rows.append(_pad([], 0))

    # Row 3: Model group headers
    hdr_row = [("任务与能力（L0/L1/L2）", 1), ("指标", 1)]
    for m_idx, model in enumerate(models_seen):
        c0 = 3 + 3 * m_idx
        merges.append(f"{_cell_ref(3, c0)}:{_cell_ref(3, c0 + 2)}")
        hdr_row.extend([(model, 1), ("", 1), ("", 1)])
    s3_rows.append(hdr_row)

    # Row 4: L0 / L1 / L2 subheaders
    sub_row = [("", 1), ("", 1)]
    for _ in models_seen:
        sub_row.extend([("L0", 1), ("L1", 1), ("L2", 1)])
    s3_rows.append(sub_row)

    rng_m = f"实验记录!$C$2:$C${last_log_row}"
    rng_t = f"实验记录!$E$2:$E${last_log_row}"
    rng_tier = f"实验记录!$F$2:$F${last_log_row}"
    rng_desk = f"实验记录!$G$2:$G${last_log_row}"
    rng_time = f"实验记录!$N$2:$N${last_log_row}"
    rng_sr = f"实验记录!$T$2:$T${last_log_row}"
    rng_sc = f"实验记录!$W$2:$W${last_log_row}"
    rng_prog = f"实验记录!$X$2:$X${last_log_row}"

    cur_row = 5
    for tid, spec in TASKS.items():
        for m_i, (lbl, vrng, mult) in enumerate([("SR (%)", rng_sr, 100), ("Score", rng_sc, 1)]):
            row_cells: list[tuple[object, int]] = [
                (f"{spec.name_zh} · {spec.capability_zh} (3/2/1)" if m_i == 0 else "", 2),
                (lbl, 0),
            ]
            for model in models_seen:
                for tier in ("L0", "L1", "L2"):
                    cnt = (
                        f'COUNTIFS({rng_m},"{model}",{rng_t},"{tid}",'
                        f'{rng_tier},"{tier}",{vrng},">=0")'
                    )
                    avg = (
                        f'AVERAGEIFS({vrng},{rng_m},"{model}",{rng_t},"{tid}",'
                        f'{rng_tier},"{tier}")*{mult}'
                    )
                    row_cells.append((f'=IF({cnt}=0,"-",{avg})', 5))
            s3_rows.append(row_cells)
            cur_row += 1

    # Semantic S
    for m_i, (lbl, vrng, mult) in enumerate([("SR (%)", rng_sr, 100), ("Score", rng_sc, 1)]):
        row_cells = [("语义切换 S（T1 2 + T5 2 = 4 题）" if m_i == 0 else "", 2), (lbl, 0)]
        for m_idx, model in enumerate(models_seen):
            c0 = 3 + 3 * m_idx
            merges.append(f"{_cell_ref(cur_row, c0)}:{_cell_ref(cur_row, c0 + 2)}")
            cnt = f'COUNTIFS({rng_m},"{model}",{rng_tier},"S",{vrng},">=0")'
            avg = f'AVERAGEIFS({vrng},{rng_m},"{model}",{rng_tier},"S")*{mult}'
            row_cells.extend([(f'=IF({cnt}=0,"-",{avg})', 5), ("", 5), ("", 5)])
        s3_rows.append(row_cells)
        cur_row += 1

    # Desktop common (18)
    for m_i, (lbl, vrng, mult) in enumerate([("SR (%)", rng_sr, 100), ("Score", rng_sc, 1)]):
        row_cells = [
            ("桌面 3 任务共同汇总（T1+T3+T5，18 题）" if m_i == 0 else "", 4),
            (lbl, 3),
        ]
        for model in models_seen:
            for tier in ("L0", "L1", "L2"):
                cnt = (
                    f'COUNTIFS({rng_m},"{model}",{rng_desk},"是",{rng_tier},"{tier}",{vrng},">=0")'
                )
                avg = (
                    f'AVERAGEIFS({vrng},{rng_m},"{model}",{rng_desk},"是",'
                    f'{rng_tier},"{tier}")*{mult}'
                )
                row_cells.append((f'=IF({cnt}=0,"-",{avg})', 3))
        s3_rows.append(row_cells)
        cur_row += 1

    # Full 6-task common (36)
    for m_i, (lbl, vrng, mult) in enumerate([("SR (%)", rng_sr, 100), ("Score", rng_sc, 1)]):
        row_cells = [("全身 6 任务共同汇总（T1–T6，36 题）" if m_i == 0 else "", 4), (lbl, 3)]
        for model in models_seen:
            for tier in ("L0", "L1", "L2"):
                cnt = f'COUNTIFS({rng_m},"{model}",{rng_tier},"{tier}",{vrng},">=0")'
                avg = f'AVERAGEIFS({vrng},{rng_m},"{model}",{rng_tier},"{tier}")*{mult}'
                row_cells.append((f'=IF({cnt}=0,"-",{avg})', 3))
        s3_rows.append(row_cells)
        cur_row += 1

    # EPH row
    eph_row: list[tuple[object, int]] = [("活跃部署吞吐率 EPH（次/有效小时）", 1), ("全已测", 1)]
    for m_idx, model in enumerate(models_seen):
        c0 = 3 + 3 * m_idx
        merges.append(f"{_cell_ref(cur_row, c0)}:{_cell_ref(cur_row, c0 + 2)}")
        tot_t = f'SUMIFS({rng_time},{rng_m},"{model}",{rng_sr},">=0")'
        tot_sr = f'SUMIFS({rng_sr},{rng_m},"{model}",{rng_sr},">=0")'
        eph_row.extend([(f'=IF({tot_t}<=0,"-",3600*{tot_sr}/{tot_t})', 3), ("", 3), ("", 3)])
    s3_rows.append(eph_row)
    cur_row += 1

    # Blank + Deployment Horizon Prog% ordered by T_demo ascending
    s3_rows.append(_pad([], 0))
    cur_row += 1
    s3_rows.append(_pad([("部署进度剖面 Prog%（按专家均时 T_demo 升序，不含语义 S）", 7)], 0))
    cur_row += 1
    ph_hdr: list[tuple[object, int]] = [("任务", 1), ("T_demo (s)", 1)]
    for m_idx, model in enumerate(models_seen):
        c0 = 3 + 3 * m_idx
        merges.append(f"{_cell_ref(cur_row, c0)}:{_cell_ref(cur_row, c0 + 2)}")
        ph_hdr.extend([(model, 1), ("", 1), ("", 1)])
    s3_rows.append(ph_hdr)
    cur_row += 1

    for tid in sorted(TASKS, key=lambda t: TASKS[t].t_demo_s):
        spec = TASKS[tid]
        prow: list[tuple[object, int]] = [
            (f"{spec.name_zh} · {spec.capability_zh}", 2),
            (spec.t_demo_s, 5),
        ]
        for m_idx, model in enumerate(models_seen):
            c0 = 3 + 3 * m_idx
            merges.append(f"{_cell_ref(cur_row, c0)}:{_cell_ref(cur_row, c0 + 2)}")
            cnt = f'COUNTIFS({rng_m},"{model}",{rng_t},"{tid}",{rng_tier},"<>S",{rng_prog},">=0")'
            avg = f'AVERAGEIFS({rng_prog},{rng_m},"{model}",{rng_t},"{tid}",{rng_tier},"<>S")'
            prow.extend([(f'=IF({cnt}=0,"-",{avg})', 5), ("", 5), ("", 5)])
        s3_rows.append(prow)
        cur_row += 1

    sheet3_xml = _build_sheet_xml(
        s3_rows,
        col_widths=[34, 11] + [8.5] * (3 * len(models_seen)),
        merges=merges,
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet3.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        '<sheet name="题卡" sheetId="1" r:id="rId1"/>'
        '<sheet name="实验记录" sheetId="2" r:id="rId2"/>'
        '<sheet name="结果汇总" sheetId="3" r:id="rId3"/>'
        "</sheets>"
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet3.xml"/>'
        '<Relationship Id="rId4" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", _STYLES_XML)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)
        zf.writestr("xl/worksheets/sheet3.xml", sheet3_xml)
    return target
