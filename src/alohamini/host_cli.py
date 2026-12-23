"""Device commands shared by the development and Raspberry Pi installations."""

import argparse
import ipaddress
import json
import logging

from alohamini.model import robot_models
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.paths import WorkspacePaths


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    value = value.lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def add_device_commands(commands):
    from alohamini.apps.network import DEFAULT_SUBNET, ROLE_OFFSETS

    commands.add_parser("paths", help="显示工作文件保存路径，不创建目录或移动文件")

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
    calibration = commands.add_parser(
        "calibrate", help="Bind USB controllers and calibrate both arms at Home"
    )
    calibration.add_argument("target", choices=("leader", "robot"))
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
        "--print_currents",
        "--print-currents",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="每秒打印全机各电机 1 秒峰值电流（mA），默认关闭",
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


def run_device_command(args):
    """Return an exit code for device commands, or None for PC commands."""
    if args.command == "network":
        from alohamini.apps.network import configure_wired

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
    if args.command == "calibrate":
        from alohamini.calibration.procedure import calibrate

        logging.basicConfig(level=logging.INFO, format="%(message)s")
        calibrate(
            args.target,
            args.robot_model,
            device_id=args.device_id,
            calibration_dir=args.calibration_dir,
            left_port=args.left_port,
            right_port=args.right_port,
            arm_profile=args.arm_profile,
        )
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
        robot = open_host(
            args.robot_model,
            calibration_file=args.calibration,
            left_port=args.left_port,
            right_port=args.right_port,
            bind_host=args.bind_host,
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
        robot.run(profile_timing=args.profile_timing, print_currents=args.print_currents)
        return 0
    return None
