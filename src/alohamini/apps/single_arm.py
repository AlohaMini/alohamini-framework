"""Everyday setup and jogging of a directly connected follower."""

from alohamini.model import robot_models


def add_arm_selection(parser):
    parser.add_argument("name", help="本机的单臂名称")
    parser.add_argument("--robot_model", choices=robot_models(), help="首次使用时指定机型")
    parser.add_argument("--variant", choices=("b2", "b2d"), help="三代臂版本")
    parser.add_argument("--port", help="指定串口，默认自动识别")
    parser.add_argument("--ids", type=int, nargs="+", help="从基座到夹爪的 ID，默认使用机型配置")


def add_arm_commands(commands):
    arm = commands.add_parser("arm", help="独立机械臂的 Home 标定和点动")
    actions = arm.add_subparsers(dest="operation", required=True)
    calibrate = actions.add_parser("calibrate", help="自动识别控制板并在 Home 标定")
    add_arm_selection(calibrate)
    jog = actions.add_parser("jog", help="按关节点动，退出时卸力")
    jog.add_argument("name")


def _jog(binding):
    import math
    import os
    import select
    import sys
    import termios
    import tty

    from alohamini.calibration.single_arm import load_arm_calibration
    from alohamini.runtime.single_arm import run_single_arm

    binding.require_control()
    values = load_arm_calibration(binding)
    names = list(binding.addresses)
    selected = None
    print(" ".join(f"{i}={name}" for i, name in enumerate(names, 1)))
    print("Select a joint, then +/- to step 1 degree. Support the arm before q to release.")
    if (
        not sys.stdin.isatty()
        or input(
            f"Support {binding.name}, clear its path. Type ENABLE to power IDs {binding.ids}: "
        ).strip()
        != "ENABLE"
    ):
        raise InterruptedError("Enable cancelled")
    fd = sys.stdin.fileno()

    def poll(positions):
        nonlocal selected
        if not select.select([fd], [], [], 0)[0]:
            return None
        key = os.read(fd, 1)
        if key in (b"", b"q", b"\x04"):
            raise StopIteration
        if key.isdigit() and 1 <= int(key) <= len(names):
            selected = names[int(key) - 1]
            print(selected, flush=True)
        if selected is None or key not in (b"+", b"-"):
            return None
        value = values[selected]
        step = -1 if value.drive_mode else 1
        target = positions[selected] + math.radians(step if key == b"+" else -step)
        limits = value.encoder_calibration()
        if (
            target < positions[selected]
            and target < limits.position_min_rad + math.radians(2)
            or target > positions[selected]
            and target > limits.position_max_rad - math.radians(2)
        ):
            print("Joint limit", flush=True)
            return None
        return {selected: target}

    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        run_single_arm(binding, poll)
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, previous)


def run_arm(args):
    from alohamini.calibration.single_arm import calibrate_arm
    from alohamini.hardware.arm_binding import ArmBinding

    if args.operation == "calibrate":
        calibrate_arm(args.name, args.robot_model, args.variant, args.port, args.ids)
    else:
        _jog(ArmBinding.load(args.name))
    return 0
