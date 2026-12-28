"""Command-line entry point for `alohamini benchmark`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset_metrics import (
    BUILTIN_DEMO_REFS_PATH,
    calibrate_demo_reference,
    load_builtin_demo_refs,
    load_demo_refs,
    save_demo_refs,
)
from .scoring import aggregate_results, load_results_jsonl, render_summary_markdown
from .suite import (
    BENCHMARK2PRO_VERSION,
    TASKS,
    VALID_TIERS,
    default_cards,
    filter_cards,
    load_suite,
    save_suite,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alohamini benchmark",
        description=(
            "AlohaMini-Bench (benchmark2pro) 题卡管理、示范基线标定、白板视觉验收与离线评分"
        ),
    )
    sub = parser.add_subparsers(dest="operation", required=True)

    ls = sub.add_parser("list", help="列出冻结的 benchmark2pro 题卡（36 通用 + 4 语义）")
    ls.add_argument("--suite", help="可选自定义题卡 YAML/JSON")
    ls.add_argument("--tasks", nargs="+", choices=sorted(TASKS))
    ls.add_argument("--tiers", nargs="+", choices=list(VALID_TIERS))
    ls.add_argument("--no-semantic", action="store_true", help="跳过仅限语言模型的语义 S 题卡")
    ls.add_argument("--desktop-only", action="store_true", help="仅显示桌面 3 任务（T1/T3/T5）")
    ls.add_argument("--format", choices=("table", "json"), default="table")

    exp = sub.add_parser("export-suite", help="导出冻结题卡为 YAML 或 JSON 文件")
    exp.add_argument("--output", required=True, help="输出路径（.yaml / .json）")
    exp.add_argument("--tasks", nargs="+", choices=sorted(TASKS))
    exp.add_argument("--tiers", nargs="+", choices=list(VALID_TIERS))

    refs_cmd = sub.add_parser("refs", help="查看仓库内置的官方 T_demo 与 L_demo 示范基线")
    refs_cmd.add_argument("--format", choices=("table", "json"), default="table")

    cal = sub.add_parser(
        "calibrate-demo",
        help="（维护者工具）从官方示范数据集重算某任务的 T_demo 与 L_demo",
    )
    cal.add_argument("dataset", help="本地示范数据集根目录（AlohaMini 或 LeRobot v3）")
    cal.add_argument("--task", required=True, choices=sorted(TASKS))
    cal.add_argument("--robot_model", default="alohamini2pro")
    cal.add_argument("--max-episodes", type=int, default=None)
    cal.add_argument("--output", help="保存或更新自定义 demo_refs.json 路径")
    cal.add_argument(
        "--update-builtin",
        action="store_true",
        help="直接更新仓库内置资产 assets/demo_refs_v1.json（仅维护者使用）",
    )

    clr = sub.add_parser("clearance", help="使用 OpenCV 自动计算 T2 白板字迹清除率")
    clr.add_argument("--before", help="开始前图像路径")
    clr.add_argument("--after", help="结束后图像路径")
    clr.add_argument("--episode-dir", help="已录制的回合目录（episodes/episode_XXXXXX）")
    clr.add_argument("--camera", help="相机名称（默认自动选择 forward/head/front/top）")
    clr.add_argument("--roi", help="可选裁剪区域 x,y,w,h")
    clr.add_argument("--min-delta", type=float, default=18.0)
    clr.add_argument("--debug", help="可选保存对比可视化图像路径")

    sc = sub.add_parser(
        "score-dataset",
        help="对已录制的真机或 EmbodiChain 仿真评估数据集离线提取轨迹指标并计算主表得分",
    )
    sc.add_argument("dataset", help="评估数据集根目录")
    sc.add_argument("--annotations", required=True, help="逐回合标注 JSONL 文件")
    sc.add_argument("--output", required=True, help="评分输出目录")
    sc.add_argument("--model-name", help="模型名称（默认从标注或目录名读取）")
    sc.add_argument("--suite", help="可选自定义题卡 YAML/JSON")
    sc.add_argument("--refs", help="可选 demo_refs.json（提供各任务 L_demo）")
    sc.add_argument("--robot_model", default="alohamini2pro")
    sc.add_argument("--source", choices=("real", "sim"), default="real")
    sc.add_argument("--no-whiteboard-cv", action="store_true", help="禁用 T2 自动视觉清除率计算")
    sc.add_argument("--whiteboard-camera", help="T2 视觉相机名")
    sc.add_argument("--whiteboard-roi", help="T2 视觉裁剪区 x,y,w,h")

    rep = sub.add_parser(
        "report", help="合并多个模型的 results.jsonl 生成标准 Markdown 与 Excel 主表"
    )
    rep.add_argument("results", nargs="+", help="一个或多个 results.jsonl 文件")
    rep.add_argument("--output", help="可选保存 Markdown 汇总路径")
    rep.add_argument("--xlsx-output", help="可选保存标准三表 Excel (.xlsx) 路径")
    rep.add_argument("--json-output", help="可选保存完整 JSON 汇总路径")

    add_r = sub.add_parser(
        "add-result",
        help=(
            "单卡补录或修正一条评测记录，并自动刷新 "
            "results.jsonl / summary.csv / summary.md / summary.xlsx"
        ),
    )
    add_r.add_argument("output_dir", help="结果目录（已有 results.jsonl 将自动合并保留旧任务）")
    add_r.add_argument(
        "--model-name", required=True, help="策略名称（任意自定义标识，如 MyPolicy）"
    )
    add_r.add_argument("--card", required=True, help="题卡编号（如 T1-L0-01）")
    add_r.add_argument("--stage", required=True, choices=("S0", "S1", "S2", "S3", "S4"))
    add_r.add_argument("--round", dest="round_index", type=int, default=1)
    add_r.add_argument("--time", dest="t_actual_s", type=float, default=None, help="实测真实秒数")
    add_r.add_argument("--path-length", dest="l_actual", type=float, default=None)
    add_r.add_argument("--safety-violation", type=int, default=None)
    add_r.add_argument("--task-violations", type=int, default=None)
    add_r.add_argument("--completed-items", type=int, default=None)
    add_r.add_argument("--clearance", dest="clearance_ratio", type=float, default=None)
    add_r.add_argument("--retries", type=int, default=None)
    add_r.add_argument(
        "--dataset", dest="dataset_root", help="可选关联已录制数据集以自动算路程与重试"
    )
    add_r.add_argument("--episode", dest="episode_index", type=int, default=None)
    add_r.add_argument("--source", choices=("real", "sim"), default=None)
    add_r.add_argument(
        "--eval-id",
        dest="eval_id",
        default=None,
        help="可选目标 eval_id（目录存在同策略多变体冲突时用于精确指定要修正的记录）",
    )
    add_r.add_argument("--notes", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.operation == "list":
        cards = load_suite(args.suite) if args.suite else default_cards()
        selected = filter_cards(
            cards,
            tasks=args.tasks,
            tiers=args.tiers,
            include_semantic=not args.no_semantic,
            desktop_only=args.desktop_only,
        )
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "version": BENCHMARK2PRO_VERSION,
                        "count": len(selected),
                        "cards": [c.to_dict() for c in selected],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(f"AlohaMini-Bench ({BENCHMARK2PRO_VERSION}) — 共 {len(selected)} 张题卡")
        print(f"{'题卡编号':<10} {'任务':<4} {'档位':<4} {'变化轴':<8} {'时限':<5} 场景布置")
        print("-" * 88)
        for card in selected:
            print(
                f"{card.card_id:<10} {card.task_id:<4} {card.tier:<4} "
                f"{card.perturbation_axis:<8} {card.h_max_s:>4.0f}s  {card.setup_zh}"
            )
        return 0

    if args.operation == "export-suite":
        selected = filter_cards(default_cards(), tasks=args.tasks, tiers=args.tiers)
        saved = save_suite(args.output, selected)
        print(f"已导出 {len(selected)} 张题卡至 {saved}")
        return 0

    if args.operation == "refs":
        refs = load_builtin_demo_refs()
        if args.format == "json":
            print(
                json.dumps(
                    {k: v.to_dict() for k, v in sorted(refs.items())},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(f"内置官方示范基线 ({BUILTIN_DEMO_REFS_PATH.name}) — 无需用户手动标定")
        print(
            f"{'任务':<5} {'官方数据集':<40} {'条数':>5} {'T_demo(s)':>10} "
            f"{'L_demo':>9}  {'初始姿':<8} 状态"
        )
        print("-" * 98)
        for tid in sorted(TASKS):
            ref = refs.get(tid)
            if ref is None:
                print(f"{tid:<5} {'-':<40} {'-':>5} {'-':>10} {'-':>9}  {'-':<8} missing")
                continue
            l_str = f"{ref.median_l_demo:.4f}" if ref.median_l_demo is not None else "pending"
            pose_str = f"ok({len(ref.initial_pose)}d)" if ref.initial_pose else "-"
            print(
                f"{tid:<5} {(ref.dataset_name or ref.dataset_root):<40} "
                f"{ref.episode_count:>5} {ref.mean_t_demo_s:>10.2f} "
                f"{l_str:>9}  {pose_str:<8} {ref.status}"
            )
        return 0

    if args.operation == "calibrate-demo":
        ref = calibrate_demo_reference(
            args.dataset,
            args.task,
            robot_model=args.robot_model,
            max_episodes=args.max_episodes,
        )
        if args.update_builtin:
            existing = load_builtin_demo_refs()
            existing[ref.task_id] = ref
            save_demo_refs(BUILTIN_DEMO_REFS_PATH, existing)
        if args.output:
            out_path = Path(args.output).expanduser()
            existing = load_demo_refs(out_path) if out_path.is_file() else {}
            existing[ref.task_id] = ref
            save_demo_refs(out_path, existing)
        print(json.dumps(ref.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.operation == "clearance":
        from .runner import _parse_roi
        from .vision import compute_episode_whiteboard_clearance, compute_whiteboard_clearance

        roi = _parse_roi(args.roi)
        if args.episode_dir:
            res = compute_episode_whiteboard_clearance(
                args.episode_dir,
                camera=args.camera,
                roi=roi,
                min_delta=args.min_delta,
                debug_output=args.debug,
            )
        elif args.before and args.after:
            res = compute_whiteboard_clearance(
                args.before,
                args.after,
                roi=roi,
                min_delta=args.min_delta,
                camera=args.camera,
                debug_output=args.debug,
            )
        else:
            raise ValueError("Specify either --episode-dir or both --before and --after")
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.operation == "score-dataset":
        from .runner import score_saved_dataset

        result = score_saved_dataset(
            args.dataset,
            args.annotations,
            output_dir=args.output,
            model_name=args.model_name,
            suite_path=args.suite,
            refs_path=args.refs,
            robot_model=args.robot_model,
            source=args.source,
            auto_whiteboard_cv=not args.no_whiteboard_cv,
            whiteboard_camera=args.whiteboard_camera,
            whiteboard_roi=args.whiteboard_roi,
        )
        print(Path(result["summary_md"]).read_text(encoding="utf-8"))
        return 0

    if args.operation == "report":
        from .excel_export import write_summary_xlsx

        records = load_results_jsonl(args.results)
        summary = aggregate_results(records)
        md = render_summary_markdown(summary)
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")
        if args.xlsx_output:
            write_summary_xlsx(records, args.xlsx_output)
        if args.json_output:
            jp = Path(args.json_output).expanduser()
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(md)
        return 0

    if args.operation == "add-result":
        from .runner import backfill_result

        res = backfill_result(
            args.output_dir,
            model_name=args.model_name,
            card_id=args.card,
            stage=args.stage,
            round_index=args.round_index,
            t_actual_s=args.t_actual_s,
            l_actual=args.l_actual,
            safety_violation=args.safety_violation,
            task_violations=args.task_violations,
            completed_items=args.completed_items,
            clearance_ratio=args.clearance_ratio,
            retries=args.retries,
            notes=args.notes,
            dataset_root=args.dataset_root,
            episode_index=args.episode_index,
            source=args.source,
            eval_id=args.eval_id,
        )
        sc = res["scored"]
        print(
            f"已写入 {sc.model_name} {sc.card_id} (R{sc.round_index}): "
            f"SR={sc.sr}, Score={sc.score:.1f}, Prog={sc.progress_pct:.1f}% -> "
            f"{res['summary_xlsx']}"
        )
        return 0

    raise ValueError(f"Unsupported benchmark operation: {args.operation}")
