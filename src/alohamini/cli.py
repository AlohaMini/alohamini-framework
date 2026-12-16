"""AlohaMini command-line entry points."""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import sys

from alohamini.client import HostClient
from alohamini.errors import AlohaMiniError
from alohamini.model import robot_models
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.paths import WorkspacePaths

_HOST_ADDRESS_HELP = "Host 的 IPv4 地址或主机名。有线直连时填写树莓派的有线地址"


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    value = value.lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def _ensemble_coefficient(value: str) -> float | None:
    if value.lower() == "none":
        return None
    try:
        from alohamini._validation import finite_number

        coefficient = float(value)
        finite_number(coefficient, "temporal ensemble coefficient")
        return coefficient
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a finite number or none") from exc


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from alohamini.environment import main as manage_environment
    from alohamini.environment import runtime_environment

    if argv[:1] == ["env"]:
        return manage_environment(argv[1:])
    try:
        with runtime_environment(argv):
            return _main(argv)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"alohamini: {exc}", file=sys.stderr)
        return 1


def _main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["agent"]:
        from alohamini.agents.cli import main as run_agent

        return run_agent(argv[1:])
    if argv[:1] == ["perception"]:
        from alohamini.perception.cli import main as perception

        return perception(argv[1:])
    if argv[:1] == ["sim"]:
        from alohamini.simulation.cli import main as simulate

        return simulate(argv[1:])
    if argv[:1] == ["collect"]:
        from alohamini.apps.collection.cli import main as collect_main

        return collect_main(argv[1:])
    if argv[:2] in (["train", "fast_rua"], ["evaluate", "fast_rua"]):
        from alohamini.rl.fast_rua.cli import main as fast_rua_main

        return fast_rua_main(argv[2:], evaluate=argv[0] == "evaluate")
    if argv[:2] in (["train", "dreamerv3"], ["evaluate", "dreamerv3"]):
        from alohamini.rl.dreamerv3.cli import main as dreamer_main

        return dreamer_main(argv[2:], evaluate=argv[0] == "evaluate")
    if argv[:2] == ["train", "qplanning"]:
        from alohamini.rl.qplanning.cli import main as train_qplanning

        return train_qplanning(argv[2:])
    if argv[:2] in (["train", "sac"], ["evaluate", "sac"]):
        from alohamini.rl.sac.cli import main as sac_main

        return sac_main(argv[2:], evaluate=argv[0] == "evaluate")
    if argv[:2] == ["train", "rlt"]:
        from alohamini.rl.rlt.cli import main as rlt_main

        return rlt_main(argv[2:])
    if argv[:2] == ["train", "monitor"]:
        from alohamini.monitor.server import main as monitor_training

        return monitor_training(argv[2:])
    if argv[:2] == ["train", "check"]:
        from alohamini.learning.resource_cli import main as check_training

        return check_training(argv[2:])
    if argv[:1] == ["train"]:
        from alohamini.learning.train import main as train_policy

        return train_policy(argv[1:])
    if argv[:1] == ["navigate"]:
        from alohamini.apps.navigation import main as navigate

        return navigate(argv[1:])
    if argv[:1] == ["inference"]:
        from alohamini.remote.cli import main as remote_inference

        return remote_inference(argv[1:])
    if argv[:2] == ["dataset", "select"]:
        from alohamini.learning.comp_selection import main as select_episodes

        return select_episodes(argv[2:])
    if argv[:2] in (["dataset", "analyze"], ["dataset", "view"]):
        try:
            from alohamini.analysis import cli as dataset_analysis

            command = dataset_analysis.view if argv[1] == "view" else dataset_analysis.main
            command(argv[2:])
            return 0
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            print(f"alohamini: {exc}", file=sys.stderr)
            return 1
    if argv[:2] == ["dataset", "edit"]:
        try:
            from alohamini.datasets.edit import main as edit_dataset

            edit_dataset(argv[2:])
            return 0
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            print(f"alohamini: {exc}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(prog="alohamini", description="AlohaMini 机器人接口")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("agent", help="机器人智能体、工具调用和回合采集")
    commands.add_parser("perception", help="视觉感知与单目深度服务")
    commands.add_parser("sim", help="EmbodiChain 仿真任务、示范数据生成与真机轨迹对照")
    commands.add_parser("collect", help="策略交互采集、人工纠错和回合评分")
    commands.add_parser("env", help="检查或同步当前代码要求的环境依赖")
    commands.add_parser(
        "train",
        help=(
            "训练策略、在线 RL（sac、dreamerv3）、Q-Planning（qplanning）、"
            "RLT（rlt）、Fast-RUA（fast_rua）、资源检查（check）和实时日志（monitor）"
        ),
    )
    commands.add_parser("inference", help="云端策略服务与树莓派本地动作执行")
    commands.add_parser("navigate", help="LightNav 指令导航、干跑、急停与服务管理")
    commands.add_parser("paths", help="显示工作文件保存路径，不创建目录或移动文件")

    from alohamini.apps.network import DEFAULT_SUBNET, ROLE_OFFSETS, configure_wired

    network = commands.add_parser("network", help="配置 Linux 直连网络")
    network_commands = network.add_subparsers(dest="operation", required=True)
    wired = network_commands.add_parser("wired", help="设置 PC 或树莓派的有线直连地址")
    wired.add_argument("--role", choices=("pc", "pi"), required=True, help="本机是 PC 或树莓派")
    wired.add_argument("--interface", help="有线网卡名，有多张网卡时可指定")
    wired.add_argument(
        "--subnet",
        type=ipaddress.IPv4Network,
        default=DEFAULT_SUBNET,
        help=(
            f"两端使用同一 IPv4 网段，默认 {DEFAULT_SUBNET}。"
            f"PC 和树莓派分别使用网段内偏移 {ROLE_OFFSETS['pc']} 和 {ROLE_OFFSETS['pi']} 的地址"
        ),
    )
    wired.add_argument("--dry-run", action="store_true", help="显示网卡和地址，无需 sudo")
    commands.add_parser(
        "find-port", help="拔下单个控制板 USB 前后对比串口；先停止遥操、数采或 Host"
    )
    cameras = commands.add_parser("find-cameras", help="查找本机 USB 相机并保存预览；先停止 Host")
    cameras.add_argument("camera_type", nargs="?", choices=["opencv"])
    cameras.add_argument("--output-dir", help="保存快照的新目录；默认位于工作目录 logs/debug/")
    cameras.add_argument("--record-time-s", type=float, default=6.0, help="采样时长；0 表示仅列出")
    datasets = commands.add_parser("dataset", help="本地数据检查、修复、视频预览和导出")
    dataset_commands = datasets.add_subparsers(dest="operation", required=True)
    dataset_commands.add_parser("select", help="拟合策略不确定性、评分与抽取微调示范")
    dataset_commands.add_parser("view", help="在 Rerun 同步回放一条录制的画面和关节曲线")
    dataset_commands.add_parser("analyze", help="Rerun 同步查看评估数据，导出图表和报告")
    dataset_commands.add_parser(
        "edit", help="本地数据集编辑：删除、拆分、合并、任务、字段、统计和视频"
    )
    for operation, help_text in (
        ("check", "只读检查数据结构、反馈、图像和保护记录"),
        ("recover", "将中断前的完整帧恢复到新目录，保留原始数据"),
        ("repair", "修复 AlohaMini 或 LeRobot v3 数据，输出到新目录"),
        ("preview", "生成 MP4 预览，不改动原始帧"),
        ("export", "导出数据集到新目录，不修改原始数据"),
        ("stats", "计算基础统计或按训练配置生成可复用统计"),
    ):
        command = dataset_commands.add_parser(operation, help=help_text)
        command.add_argument("root", help="本地数据集目录")
        if operation == "check":
            command.add_argument("--decode-images", action="store_true", help="完整解码所有图像")
            command.add_argument(
                "--decode-videos", action="store_true", help="逐帧检查视频及时间戳"
            )
            command.add_argument("--output-json", help="将检查报告保存到新 JSON 文件")
            command.add_argument("--fail-on-warnings", action="store_true")
        elif operation == "preview":
            command.add_argument("--output", help="新目录；默认保存在数据集的 previews/ 下")
        elif operation == "stats":
            command.add_argument("--output", required=True, help="数据集目录外的新 JSON 文件")
        else:
            command.add_argument(
                "--output", required=True,
                help="输出到新目录；评分回合可指定原采集目录下的 lerobot_v3 以追加导出"
                if operation == "export" else "尚不存在的新目录",
            )
        if operation == "stats":
            command.add_argument("--config", help="训练 JSON 配置；省略时仅统计原始数值字段")
        if operation == "export":
            command.add_argument(
                "--format",
                type=lambda value: "alohamini" if value == "native" else value,
                choices=("alohamini", "lerobot-v3"),
                default="alohamini",
            )
            command.add_argument(
                "--state", help="可选重组 state；默认保留原记录的关节位置、底盘速度、升降高度"
            )
            command.add_argument(
                "--vision-only",
                action="store_true",
                help="从已有图像型 v3 导出纯视觉副本，保留 action 和索引",
            )
    replayer = commands.add_parser("replay", help="通过 Host 回放本地数据集的动作目标")
    replayer.add_argument("--gui", action="store_true", help="通过桌面协议接收停止并输出进度")
    replayer.add_argument("--dataset", "--dataset.repo_id", dest="dataset_name", required=True)
    replayer.add_argument("--root", "--dataset.root", dest="root", help="本地数据集自定义目录")
    replayer.add_argument(
        "--host", "--robot.remote_ip", dest="host", required=True, help=_HOST_ADDRESS_HELP
    )
    replayer.add_argument(
        "--robot_model",
        "--robot.robot_model",
        dest="robot_model",
        required=True,
        choices=robot_models(),
    )
    replayer.add_argument("--episode", "--dataset.episode", dest="episode", type=int, default=0)
    replayer.add_argument("--fps", "--replay.fps", dest="fps", type=float)
    replayer.add_argument("--speed", "--replay.speed", dest="speed", type=float, default=1.0)
    replayer.add_argument("--verbose-actions", action="store_true")
    evaluator = commands.add_parser(
        "evaluate",
        help="运行本地策略并可选录制评估数据",
        epilog="仿真评估见 alohamini evaluate sac --help 或 alohamini evaluate fast_rua --help",
    )
    evaluator.add_argument("--gui", action="store_true", help="通过桌面协议接收停止并输出进度")
    from alohamini.apps.policy_cli import add_policy_arguments

    add_policy_arguments(evaluator)
    recorder = commands.add_parser("record", help="双主臂多频率数采，本地保存，不上传")
    recorder.add_argument("--gui", action="store_true", help="通过逐行 JSON 控制采集并在结束后检查数据")
    recorder.add_argument("--keyboard", dest="keyboard_enabled", action=argparse.BooleanOptionalAction,
                          default=None, help="桌面采集时同时启用键盘遥操，默认只使用主臂")
    recorder.add_argument(
        "--dataset",
        "--dataset.repo_id",
        dest="dataset_name",
        required=True,
        help="本地数据集名称；用 --root 指定自定义目录",
    )
    recorder.add_argument("--root", "--dataset.root", dest="root")
    recorder.add_argument(
        "--host", "--robot.remote_ip", dest="host", required=True, help=_HOST_ADDRESS_HELP
    )
    recorder.add_argument(
        "--robot_model",
        "--robot.robot_model",
        dest="robot_model",
        required=True,
        choices=robot_models(),
    )
    recorder.add_argument("--task", "--dataset.single_task", dest="task", required=True)
    recorder.add_argument("--fps", "--dataset.fps", dest="fps", type=int, default=30)
    recorder.add_argument(
        "--video-encoding-workers",
        type=int,
        default=None,
        help="并行编码的相机数量上限（默认按启用的相机数量）",
    )
    recorder.add_argument(
        "--video-encoder",
        choices=("cpu", "nvenc", "videotoolbox"),
        default="cpu",
        help="H.264 编码器：CPU、NVIDIA NVENC 或 Apple VideoToolbox（不可用时回退 CPU）",
    )
    recorder.add_argument(
        "--background-video-encoding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="采集时后台编码，原始 JPEG 保留至保存成功（默认开启）",
    )
    recorder.add_argument(
        "--video-encoding-memory-mib",
        type=int,
        default=2048,
        help="编码子进程的内存限额，单位 MiB（默认 2048）",
    )
    recorder.add_argument(
        "--num_episodes", "--dataset.num_episodes", dest="num_episodes", type=int, default=1
    )
    recorder.add_argument(
        "--episode_time", "--dataset.episode_time_s", dest="episode_time_s", type=float, default=60
    )
    recorder.add_argument(
        "--reset_time", "--dataset.reset_time_s", dest="reset_time_s", type=float, default=10
    )
    recorder.add_argument("--teleop.id", "--leader_id", dest="leader_id")
    recorder.add_argument(
        "--teleop.arm_profile",
        "--arm_profile",
        dest="arm_profile",
        choices=("so-arm-5dof", "am-leader-6dof"),
    )
    recorder.add_argument("--calibration_dir")
    recorder.add_argument("--left_port", default="/dev/am_arm_leader_left")
    recorder.add_argument("--right_port", default="/dev/am_arm_leader_right")
    recorder.add_argument("--resume", action="store_true")
    recorder.add_argument(
        "--fixed-dataset",
        help="从参考数据集恢复全部固定目标，填写工作区数据集名称或绝对路径",
    )
    recorder.add_argument(
        "--action",
        help="控制的动作组或字段，逗号分隔，如 arm_left,lift_axis。新录制默认 all",
    )
    recorder.add_argument(
        "--fixed-dimensions",
        nargs="+",
        help="固定具名维度或 arm_left/arm_right/lift_axis/base；首次保存当前位置，续录继承",
    )
    recorder.add_argument(
        "--profile_timing",
        "--profile-timing",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="显示采集耗时和保存分段计时，默认关闭",
    )
    recorder.add_argument(
        "--display_data", "--display-data", type=parse_bool, nargs="?", const=True, default=False
    )
    calibration = commands.add_parser(
        "calibrate", help="Bind USB controllers and calibrate both arms at Home"
    )
    calibration.add_argument("target", choices=("leader", "robot"))
    calibration.add_argument("--gui", action="store_true", help="通过逐行 JSON 处理桌面标定交互")
    calibration.add_argument(
        "--robot_model", required=True, choices=("alohamini2", "alohamini2pro", "alohamini2edu")
    )
    calibration.add_argument(
        "--id", "--teleop.id", dest="device_id", help="Calibration ID used by teleoperation or Host"
    )
    calibration.add_argument(
        "--calibration_dir",
        help="Calibration directory; defaults to the leader USB pair or robot ID",
    )
    calibration.add_argument(
        "--left_port", help="Left serial port; defaults to the arm's USB alias"
    )
    calibration.add_argument(
        "--right_port", help="Right serial port; defaults to the arm's USB alias"
    )
    calibration.add_argument(
        "--teleop.arm_profile",
        "--arm_profile",
        dest="arm_profile",
        choices=("am-leader-6dof",),
        help="Leader profile; defaults to the selected robot model",
    )
    host = commands.add_parser(
        "host", help="启动硬件 Host：使能并回零；启动前支撑双臂、清空升降下降路径"
    )
    host.add_argument(
        "--robot_model", required=True, choices=robot_models()
    )
    host.add_argument(
        "--calibration", help="本机标定 JSON；默认取工作目录 calibration/robots/AlohaMiniRobot.json"
    )
    host.add_argument("--left_port", default="/dev/am_arm_follower_left")
    host.add_argument("--right_port", default="/dev/am_arm_follower_right")
    host.add_argument(
        "--bind_host",
        default="0.0.0.0",
        help="Host 本机的监听地址，默认 0.0.0.0。请在可信的机器人网络中使用",
    )
    host.add_argument(
        "--profile_timing",
        "--profile-timing",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="每秒打印 Host、总线、动作和相机耗时，默认关闭",
    )
    host.add_argument(
        "--use_degrees", action="store_true", help="关节使用旧角度模式，夹爪仍为 0–100"
    )
    host.add_argument(
        "--right-arm-pid", choices=("default", "tuned"), default="default",
        help="AlohaMini2Pro 右肩和右肘 PID，可选空载台架实测配置",
    )
    host.add_argument(
        "--right-arm-gravity", action="store_true",
        help="AlohaMini2Pro 右臂空载重力补偿，要求 Home 参考标定",
    )
    host.add_argument(
        "--camera-mjpeg", action=argparse.BooleanOptionalAction, default=True,
        help="默认使用 MJPG 全速采集，5557 预览直传最高 15 fps；关闭 MJPG 可兼容旧相机",
    )
    host.add_argument(
        "--cameras",
        nargs="*",
        default=None,
        choices=CAMERA_NAMES,
        help="默认使用机型配置；仅传 --cameras 则不启用相机",
    )
    host.add_argument("--realsense-serial", help="forward_d435i 的 RealSense 设备序列号")
    host.add_argument(
        "--realsense-depth", action="store_true", help="启用 D435i 深度采集，供 detect-3d 按需订阅",
    )
    host.add_argument(
        "--rgbd-fps", type=int, choices=(5, 10), help="RGB-D 发布频率，默认 5 Hz",
    )
    host.add_argument(
        "--realsense-imu", action="store_true", help="随 D435i RGB-D 流附带原始加速度和角速度",
    )
    detect = commands.add_parser("detect-3d", help="从 Host 的 D435i 彩色和深度流定位目标")
    detect.add_argument("--host", required=True, help=_HOST_ADDRESS_HELP)
    detect.add_argument("--port", type=int, default=5557, help="Host 相机端口")
    detect.add_argument("--weights", required=True, help="本地 YOLO 检测权重文件")
    detect.add_argument("--device", help="YOLO 推理设备，例如 cpu 或 0")
    detect.add_argument("--confidence", type=float, default=0.5, help="最低检测置信度")
    detect.add_argument("--class-id", type=int, help="仅输出指定类别编号")
    detect.add_argument("--extrinsic", help="已验收的 forward_d435i 外参 YAML")
    detect.add_argument("--target-frame", help="外参的目标坐标系，固定前视相机使用 base_link")
    detect.add_argument(
        "--publish", action="store_true", help="将标定后的目标发布到本机 127.0.0.1:5558",
    )
    teleop = commands.add_parser("teleoperate", help="双主臂与键盘遥操；使用已有标定")
    teleop.add_argument("--gui", action="store_true", help="通过桌面协议接收停止并输出进度")
    teleop.add_argument("--verify", action="store_true", help="通过桌面工作流验证双臂跟随")
    teleop.add_argument(
        "--host",
        "--robot.remote_ip",
        "--remote_ip",
        dest="host",
        default="127.0.0.1",
        help=_HOST_ADDRESS_HELP,
    )
    teleop.add_argument(
        "--robot_model",
        "--robot.robot_model",
        dest="robot_model",
        required=True,
        choices=robot_models(),
    )
    teleop.add_argument(
        "--leader_id",
        "--teleop.id",
        dest="leader_id",
        help="主臂标定 ID；默认按型号选择 so101_leader_bi 或 am_leader_bi",
    )
    teleop.add_argument("--calibration_dir", help="左右主臂标定 JSON 所在目录")
    teleop.add_argument("--left_port", default="/dev/am_arm_leader_left")
    teleop.add_argument("--right_port", default="/dev/am_arm_leader_right")
    teleop.add_argument("--no_leader", action="store_true", help="只用键盘控制底盘与升降")
    teleop.add_argument("--no_keyboard", action="store_true", help="只用主臂；适用于无 X11 桌面")
    teleop.add_argument("--no_robot", action="store_true", help="不连接 Host，只显示主臂与键盘输入")
    teleop.add_argument("--no_preview", action="store_true", help="关闭 Rerun 和相机请求")
    teleop.add_argument(
        "--tracking", action="store_true", help="记录双臂关节跟随误差与电流到 logs/tracking/"
    )
    teleop.add_argument("--fps", type=int, default=50, help="控制频率，1–50 Hz")
    teleop.add_argument("--camera-fps", type=int, default=30, help="相机请求频率，不超过控制频率")
    teleop.add_argument(
        "--teleop.arm_profile",
        "--arm_profile",
        dest="arm_profile",
        choices=("so-arm-5dof", "am-leader-6dof"),
        help="可省略，按整机型号选择；显式指定时核对是否匹配",
    )
    preview = commands.add_parser("preview", help="查看或配置本机 Rerun 预览驱动")
    preview_options = preview.add_mutually_exclusive_group()
    preview_options.add_argument(
        "--intel", action="store_true", help="在 Linux 查找并使用 Intel Vulkan"
    )
    preview_options.add_argument("--vulkan-driver-file", help="保存 Vulkan 驱动清单的绝对路径")
    preview_options.add_argument("--reset", action="store_true", help="恢复自动选择驱动")
    inspect = commands.add_parser("inspect", help="只读查询现有 Host 状态，不发送运动命令")
    inspect.add_argument("--host", required=True, help=_HOST_ADDRESS_HELP)
    inspect.add_argument("--port", type=int, default=5556, help="状态端口，默认 5556")
    inspect.add_argument("--model", help="预期型号，不匹配时报告错误")
    inspect.add_argument("--timeout", type=float, default=1.0, help="请求超时秒数，默认 1")
    advertiser = commands.add_parser("advertise", help="常驻广播设备身份，不开启电机或相机")
    advertiser.add_argument("--robot_model", required=True, choices=("alohamini1", "alohamini2", "alohamini2pro"))
    advertiser.add_argument("--name", help="局域网中显示的机器人名称；默认使用主机名")
    advertiser.add_argument("--bind_host", default="0.0.0.0", help="发布设备的 IPv4 网络接口")
    discovery = commands.add_parser("discover", help="发现局域网中主动广播的机器人")
    discovery.add_argument("--timeout-s", type=float, default=3.0, help="等待秒数，最多 10 秒")
    discovery.add_argument("--json", action="store_true", help="输出设备列表 JSON")
    args = parser.parse_args(argv)
    try:
        if args.command == "advertise":
            from alohamini.discovery import advertise_device

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            advertise_device(
                WorkspacePaths(), args.robot_model, name=args.name, bind_host=args.bind_host
            )
            return 0
        if args.command == "discover":
            from dataclasses import asdict

            from alohamini.discovery import discover_robots

            robots = discover_robots(args.timeout_s)
            if args.json:
                print(json.dumps([asdict(robot) for robot in robots], ensure_ascii=False))
                return 0
            for robot in robots:
                print(
                    f"{robot.name} · {robot.device_id} · {robot.robot_model} · "
                    f"{', '.join(robot.addresses)}:{robot.state_port}"
                )
            if not robots:
                print("未发现设备，请确认设备发现服务已启动且在同一局域网")
            return 0
        if args.command == "detect-3d":
            from alohamini.apps.detect_3d import detect_3d

            detect_3d(args)
            return 0
        if args.command == "network":
            configure_wired(
                role=args.role, interface=args.interface, subnet=args.subnet, dry_run=args.dry_run,
            )
            return 0
        if args.command == "find-port":
            from alohamini.hardware.find_port import find_port

            find_port()
            return 0
        if args.command == "find-cameras":
            from alohamini.hardware.find_cameras import save_images_from_all_cameras

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            save_images_from_all_cameras(args.output_dir, args.record_time_s, args.camera_type)
            return 0
        if args.command == "dataset":
            from alohamini.datasets.tools import (
                check_dataset,
                export_dataset,
                print_report,
                repair_dataset,
            )

            if args.operation == "check":
                report = check_dataset(
                    args.root, decode_images=args.decode_images, decode_videos=args.decode_videos
                )
                if args.output_json:
                    from pathlib import Path

                    target = Path(args.output_json).expanduser().absolute()
                    if target.resolve().is_relative_to(Path(args.root).expanduser().resolve()):
                        raise ValueError("Check report must be outside the source dataset")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("x", encoding="utf-8") as stream:
                        json.dump(report, stream, ensure_ascii=False, indent=2)
                        stream.write("\n")
            elif args.operation == "stats":
                from alohamini.learning.statistics import prepare_statistics

                path = prepare_statistics(args.root, args.output, config=args.config)
                print(f"Statistics: {path}")
                return 0
            elif args.operation == "preview":
                from alohamini.datasets.video import generate_previews

                result = generate_previews(args.root, args.output)
                print(
                    f"Previews: {result['output']} "
                    f"(generated={result['generated']}, reused={result['reused']})"
                )
                return 0
            elif args.operation == "repair":
                report = repair_dataset(args.root, args.output)
            elif args.operation == "export" and args.format == "lerobot-v3":
                from alohamini.datasets.lerobotv3 import export_lerobot
                from alohamini.datasets.record import StateSelection

                selection = args.state if args.state is not None else StateSelection.DEFAULT
                if args.vision_only and args.state is not None:
                    raise ValueError("--vision-only cannot be combined with --state")
                report = export_lerobot(
                    args.root, args.output, state=selection, vision_only=args.vision_only
                )
            else:
                if getattr(args, "state", None) is not None or getattr(args, "vision_only", False):
                    raise ValueError("--state/--vision-only require --format lerobot-v3")
                report = export_dataset(args.root, args.output, recover=args.operation == "recover")
            if "published_episodes" in report:
                print(
                    f"已导出 {report['published_episodes']} 个已评分回合到 {report['dataset_root']}"
                )
                return 0
            print_report(report, summarize_warnings=args.operation == "export")
            if args.operation == "export" and report["valid"]:
                print("Export completed; recorded timestamps were not resampled.")
            return int(
                not report["valid"]
                or (getattr(args, "fail_on_warnings", False) and report["warnings"] > 0)
            )
        if args.command == "evaluate":
            from alohamini.apps.policy_cli import run_policy

            return run_policy(vars(args).copy())
        if args.command == "replay":
            from alohamini.apps.replay import replay

            logging.basicConfig(level=logging.WARNING, format="%(message)s")
            options = vars(args).copy()
            options.pop("command")
            if options.pop("gui"):
                from alohamini.interaction import run_desktop_operation

                return run_desktop_operation("replaying", replay, **options)
            replay(**options)
            return 0
        if args.command == "record":
            from alohamini.apps.recording import record

            logging.basicConfig(level=logging.WARNING, format="%(message)s")
            options = vars(args).copy()
            options.pop("command")
            gui = options.pop("gui")
            keyboard_enabled = options.pop("keyboard_enabled")
            if gui:
                from alohamini.apps.recording_interaction import run_gui_recording

                return run_gui_recording(**options, keyboard_enabled=bool(keyboard_enabled))
            record(**options)
            return 0
        if args.command == "calibrate":
            from alohamini.calibration.procedure import calibrate

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            options = dict(
                target=args.target,
                robot_model=args.robot_model,
                device_id=args.device_id,
                calibration_dir=args.calibration_dir,
                left_port=args.left_port,
                right_port=args.right_port,
                arm_profile=args.arm_profile,
            )
            if args.gui:
                from alohamini.calibration.interaction import run_gui_calibration

                return run_gui_calibration(**options)
            calibrate(**options)
            return 0
        if args.command == "paths":
            paths = WorkspacePaths()
            print(
                json.dumps(
                    {
                        name: str(getattr(paths, name))
                        for name in ("root", "calibration", "datasets", "runs", "incoming", "logs")
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.command == "host":
            from alohamini.hardware.camera import CameraConfig
            from alohamini.runtime.startup import open_host

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            if args.cameras is not None and len(set(args.cameras)) != len(args.cameras):
                raise ValueError("Camera names must be unique")
            if ("forward_d435i" in (args.cameras or ())) != (args.realsense_serial is not None):
                raise ValueError("Select forward_d435i and --realsense-serial together")
            if args.realsense_depth and not args.realsense_serial:
                raise ValueError("--realsense-depth requires forward_d435i and --realsense-serial")
            if args.rgbd_fps is not None and not args.realsense_depth:
                raise ValueError("--rgbd-fps requires --realsense-depth")
            if args.realsense_imu and not args.realsense_depth:
                raise ValueError("--realsense-imu requires --realsense-depth")
            from alohamini.discovery import load_identity

            identity = load_identity(WorkspacePaths())
            robot = open_host(
                args.robot_model,
                calibration_file=args.calibration,
                left_port=args.left_port,
                right_port=args.right_port,
                bind_host=args.bind_host,
                device_id=identity.device_id,
                use_degrees=args.use_degrees,
                camera_mjpeg=args.camera_mjpeg,
                right_arm_pid=args.right_arm_pid,
                right_arm_gravity=args.right_arm_gravity,
                cameras=(
                    None if args.cameras is None else
                    {
                        name: (
                            CameraConfig(
                                None, realsense_serial=args.realsense_serial,
                                realsense_depth=args.realsense_depth,
                                realsense_imu=args.realsense_imu,
                                rgbd_fps=args.rgbd_fps or 5,
                            )
                            if name == "forward_d435i"
                            else CameraConfig(f"/dev/am_camera_{name}")
                        )
                        for name in args.cameras
                    }
                ),
            )
            robot.run(profile_timing=args.profile_timing)
            return 0
        if args.command == "teleoperate":
            from alohamini.apps.teleoperation import teleoperate, verify_teleoperation

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            options = vars(args).copy()
            options.pop("command")
            host, model = options.pop("host"), options.pop("robot_model")
            desktop = options.pop("gui")
            if options.pop("verify"):
                return verify_teleoperation(host, model, **options)
            if desktop:
                from alohamini.interaction import run_desktop_operation

                return run_desktop_operation("teleoperating", teleoperate, host, model, **options)
            teleoperate(host, model, **options)
            return 0
        if args.command == "preview":
            from alohamini.apps.preview_config import (
                find_intel_vulkan_driver,
                preview_config_path,
                read_vulkan_driver,
                save_vulkan_driver,
            )

            config = preview_config_path()
            if args.reset:
                config.unlink(missing_ok=True)
                driver = None
            elif args.intel:
                driver = save_vulkan_driver(config, find_intel_vulkan_driver())
            elif args.vulkan_driver_file is not None:
                driver = save_vulkan_driver(config, args.vulkan_driver_file)
            else:
                driver = read_vulkan_driver(config)
            print(f"Rerun Viewer Vulkan driver: {driver or 'automatic'} ({config})")
            return 0
        with HostClient(
            args.host, port=args.port, expected_model=args.model, timeout_s=args.timeout
        ) as client:
            snapshot = client.read()
        print(json.dumps(snapshot.payload, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (AlohaMiniError, ValueError, ImportError, OSError, RuntimeError, EOFError) as exc:
        print(f"alohamini: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
