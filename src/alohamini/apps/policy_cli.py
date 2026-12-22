"""Policy loading and execution options shared by evaluation and correction collection."""

import argparse
import json
import logging

from alohamini.model import robot_models


def add_policy_arguments(parser, *, dataset_required=False, benchmark_options=False):
    from alohamini.cli import _HOST_ADDRESS_HELP, _ensemble_coefficient
    from alohamini.rl.qplanning.configuration import add_planner_options

    add_planner_options(parser)
    parser.add_argument(
        "--host", "--robot.remote_ip", dest="host", required=True, help=_HOST_ADDRESS_HELP
    )
    parser.add_argument(
        "--robot_model",
        "--robot.robot_model",
        dest="robot_model",
        required=True,
        choices=robot_models(),
    )
    policy_source = parser.add_mutually_exclusive_group(required=True)
    policy_source.add_argument(
        "--policy",
        dest="policy_factory",
        help="可导入的 module:factory，工厂函数返回策略对象",
    )
    policy_source.add_argument(
        "--policy.path", dest="checkpoint", help="本地 AlohaMini 策略 checkpoint"
    )
    parser.add_argument("--device", help="checkpoint 推理设备，默认 cuda")
    parser.add_argument(
        "--language-replan-interval-s",
        dest="language_replan_interval_s",
        type=float,
        default=argparse.SUPPRESS,
        help="支持语言规划的策略按观测时间周期更新子任务",
    )
    parser.add_argument(
        "--goal-images",
        dest="goal_images",
        type=json.loads,
        default=argparse.SUPPRESS,
        help='目标图像映射，例如 {"forward":"/path/goal.png"}；仅用于支持视觉目标的策略',
    )
    from alohamini.trajectory_execution import add_inference_arguments

    add_inference_arguments(parser)
    parser.add_argument(
        "--policy.time_scale", dest="time_scale", type=float, default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--policy.n_action_steps",
        dest="n_action_steps",
        type=int,
        default=argparse.SUPPRESS,
        help="执行多少个动作后重新预测，省略时沿用 checkpoint",
    )
    parser.add_argument(
        "--policy.temporal_ensemble_coeff",
        dest="temporal_ensemble_coeff",
        type=_ensemble_coefficient,
        default=argparse.SUPPRESS,
        help="ACT 融合系数；none 关闭，0 等权融合，省略时沿用 checkpoint",
    )
    parser.add_argument(
        "--fixed-dimensions",
        nargs="+",
        default=argparse.SUPPRESS,
        help="固定维度或 arm_left/arm_right/lift_axis/base；新增维度使用训练动作均值",
    )
    parser.add_argument(
        "--fixed-current",
        nargs="+",
        default=argparse.SUPPRESS,
        help=(
            "固定所选维度在推理启动时的实测位置，无需训练数据集；"
            "可选 arm_left/arm_right/lift_axis/base"
        ),
    )
    parser.add_argument(
        "--fixed-dataset",
        default=argparse.SUPPRESS,
        help="旧 checkpoint 计算固定均值所用的原训练数据集",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--calibration-mode",
        choices=("strict", "normalized", "legacy_normalized"),
        default=argparse.SUPPRESS,
        help="strict 要求训练标定一致；normalized 迁移已知标定；legacy_normalized 声明旧数据为"
        "关节[-100,100]/夹爪[0,100]、底盘m/s及deg/s、升降mm，并绑定当前Host标定",
    )
    parser.add_argument("--episode_time", dest="episode_time_s", type=float, default=60)
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--reset_time", dest="reset_time_s", type=float, default=10)
    parser.add_argument(
        "--dataset", dest="dataset_name", required=dataset_required, help="本地数据集名称"
    )
    parser.add_argument("--task", default="robot task")
    if benchmark_options:
        from alohamini.benchmark.suite import TASKS, VALID_TIERS

        bench = parser.add_argument_group(
            "benchmark2pro",
            "AlohaMini-Bench 36+4 标准化评测模式（复用于真机录制与后续仿真统一计分）",
        )
        bench.add_argument(
            "--benchmark2pro",
            action="store_true",
            default=False,
            help="启用 AlohaMini-Bench benchmark2pro 逐卡评测、轨迹提取与自动汇总",
        )
        bench.add_argument(
            "--model-name",
            dest="benchmark_model_name",
            default=None,
            help="报告中展示的策略名称（默认取 checkpoint 目录名或 policy）",
        )
        bench.add_argument("--benchmark-suite", help="可选自定义题卡 YAML/JSON 路径")
        bench.add_argument(
            "--benchmark-tasks",
            nargs="+",
            choices=sorted(TASKS),
            help="仅评测指定任务（如 T1 T3 T5）",
        )
        bench.add_argument(
            "--benchmark-tiers",
            nargs="+",
            choices=list(VALID_TIERS),
            help="仅评测指定难度档位（L0 / L1 / L2 / S）",
        )
        bench.add_argument(
            "--benchmark-cards",
            nargs="+",
            help="仅评测指定题卡编号（如 T1-L0-01 T2-L1-01）",
        )
        bench.add_argument(
            "--benchmark-no-semantic",
            action="store_true",
            default=False,
            help="跳过仅限语言策略的语义 S 题卡（例如评测无语言 ACT）",
        )
        bench.add_argument(
            "--benchmark-desktop-only",
            action="store_true",
            default=False,
            help="仅评测桌面 3 任务（T1 / T3 / T5）",
        )
        bench.add_argument(
            "--benchmark-repeats",
            type=int,
            default=1,
            help="每张题卡重复轮数 K（筛选用 1，正式论文 Mean±SD 建议 2 或 3）",
        )
        bench.add_argument(
            "--benchmark-order",
            choices=("card", "round"),
            default="card",
            help="重复轮次顺序：card（默认，同一题卡连续跑完 K 次减少换道具）或 round（整轮交错）",
        )
        bench.add_argument(
            "--auto-reset",
            dest="benchmark_auto_reset",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "下一卡推理前自动将双臂和升降平滑复位回初始待机姿态"
                "（默认开启，可用 --no-auto-reset 关闭）"
            ),
        )
        bench.add_argument(
            "--benchmark-refs",
            help="可选自定义 demo_refs.json 覆盖；默认已自动加载仓库内置官方基线",
        )
        bench.add_argument(
            "--benchmark-output",
            help="评测结果输出目录（results.jsonl / summary.csv / summary.md）",
        )
        bench.add_argument(
            "--whiteboard-camera",
            help="T2 白板视觉清除率计算使用的相机名称（默认自动选择前视相机）",
        )
        bench.add_argument(
            "--whiteboard-roi",
            help="T2 白板裁剪区域 x,y,w,h（可选）",
        )
        bench.add_argument(
            "--benchmark-resume",
            action="store_true",
            default=False,
            help="断点续测：跳过 output/results.jsonl 中已完成的 (round, card_id)",
        )
        bench.add_argument(
            "--benchmark-non-interactive",
            action="store_true",
            default=False,
            help="非交互模式（自动跑完所选题卡，供脚本或仿真联调使用）",
        )


def run_policy(options, *, dagger=None):
    from alohamini.apps.evaluation import evaluate

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    options.pop("command")
    benchmark2pro = bool(options.pop("benchmark2pro", False))
    benchmark_kwargs = {
        "model_name": options.pop("benchmark_model_name", None),
        "suite_path": options.pop("benchmark_suite", None),
        "tasks": options.pop("benchmark_tasks", None),
        "tiers": options.pop("benchmark_tiers", None),
        "card_ids": options.pop("benchmark_cards", None),
        "include_semantic": not bool(options.pop("benchmark_no_semantic", False)),
        "desktop_only": bool(options.pop("benchmark_desktop_only", False)),
        "repeats": options.pop("benchmark_repeats", 1),
        "order": options.pop("benchmark_order", "card"),
        "auto_reset": bool(options.pop("benchmark_auto_reset", True)),
        "refs_path": options.pop("benchmark_refs", None),
        "output_dir": options.pop("benchmark_output", None),
        "whiteboard_camera": options.pop("whiteboard_camera", None),
        "whiteboard_roi": options.pop("whiteboard_roi", None),
        "resume": bool(options.pop("benchmark_resume", False)),
        "non_interactive": bool(options.pop("benchmark_non_interactive", False)),
    }
    if benchmark2pro and dagger is not None:
        raise ValueError("--benchmark2pro cannot be combined with DAgger collection")
    if dagger is not None:
        options["dagger"] = dagger
    checkpoint = options.pop("checkpoint")
    device = options.pop("device")
    from alohamini.trajectory_execution import pop_inference_options

    execution = pop_inference_options(options)
    from alohamini.rl.qplanning.configuration import pop_planner_options

    planner_options = pop_planner_options(options)
    qplanner_path = options.pop("qplanner_path", None)
    overrides = {
        key: options.pop(key)
        for key in (
            "n_action_steps",
            "temporal_ensemble_coeff",
            "fixed_dimensions",
            "fixed_dataset",
            "fixed_current",
            "calibration_mode",
            "goal_images",
            "time_scale",
            "language_replan_interval_s",
        )
        if key in options
    }
    if execution.continuity == "blend" and execution.enabled and "n_action_steps" in overrides:
        raise ValueError(
            "Async blend uses --inference.replan_interval_s instead of --policy.n_action_steps"
        )
    if checkpoint is not None:
        from pathlib import Path

        if not (Path(checkpoint).expanduser() / "policy.json").is_file():
            raise ValueError(
                "Expected an AlohaMini checkpoint; use the LeRobot fork for LeRobot checkpoints"
            )

        def load_checkpoint():
            from alohamini.learning.policy import NativePolicy

            # For a crossfade this is a scheduling interval. Preserve the full
            # checkpoint horizon, including models with a fixed native queue.
            settings = dict(overrides)
            blend_steps = None
            if execution.continuity == "blend" and not execution.enabled:
                blend_steps = settings.pop("n_action_steps", None)
            policy = NativePolicy(
                checkpoint,
                device=device or "cuda",
                task=options["task"],
                **(
                    {"robot_model": options["robot_model"]}
                    if overrides.get("calibration_mode") == "legacy_normalized"
                    else {}
                ),
                **settings,
            )
            if qplanner_path:
                from alohamini.rl.qplanning.deployment import attach

                attach(policy, qplanner_path, **planner_options)
            from alohamini.learning.trajectory_execution import prepare_execution

            return prepare_execution(
                policy, execution, control_fps=options["fps"], blend_steps=blend_steps
            )

        options["policy_factory"] = load_checkpoint
    elif qplanner_path or device is not None or overrides or execution != type(execution)():
        raise ValueError("Checkpoint options require --policy.path, not --policy")
    if benchmark2pro:
        from pathlib import Path

        from alohamini.benchmark.runner import run_benchmark2pro

        inferred_model = benchmark_kwargs.pop("model_name")
        if inferred_model is None:
            if checkpoint is not None:
                inferred_model = Path(checkpoint).expanduser().resolve().name
            else:
                inferred_model = "policy"
        run_benchmark2pro(
            options["host"],
            options["robot_model"],
            policy_factory=options["policy_factory"],
            fps=options["fps"],
            reset_time_s=options["reset_time_s"],
            dataset_name=options.get("dataset_name"),
            model_name=inferred_model,
            **benchmark_kwargs,
        )
        return 0
    evaluate(**options)
    return 0
