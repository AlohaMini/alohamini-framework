"""Command-line options for PC perception services."""

import argparse
from pathlib import Path

from alohamini.paths import WorkspacePaths


def add_depth_options(parser, *, port):
    parser.add_argument("--model", choices=("metric3d",), default="metric3d", help="单目深度模型")
    parser.add_argument("--width", type=int, choices=(384, 518), default=384, help="推理宽度")
    parser.add_argument(
        "--openvo",
        type=Path,
        default=WorkspacePaths().pretrained / "openvo",
        help="Metric3D 源码和权重的根目录",
    )
    parser.add_argument("--port", type=int, default=port, help="本地服务端口")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alohamini perception")
    commands = parser.add_subparsers(dest="command", required=True)
    depth = commands.add_parser(
        "depth",
        help="启动单目深度服务",
        description="为已去畸变的 RGB 图像估计光轴深度，单位为米。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_depth_options(depth, port=18644)
    args = parser.parse_args(argv)
    try:
        from .depth_service import serve

        serve(args)
    except ImportError as exc:
        raise RuntimeError(
            f"深度服务依赖加载失败（{exc}）。请在 PC 环境运行 "
            "python -m pip install --no-build-isolation -e '.[depth]'"
        ) from exc
    except KeyboardInterrupt:
        return 130
    return 0
