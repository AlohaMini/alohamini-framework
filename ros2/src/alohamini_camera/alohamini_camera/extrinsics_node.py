from __future__ import annotations

from pathlib import Path

import rclpy
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from alohamini.calibration.camera_extrinsics import load_extrinsic, resolve_extrinsic_path
from alohamini.calibration.camera_info import check_contained_calibration_file
from alohamini.paths import WorkspacePaths

from .camera_info import resolve_use_model_defaults


def resolve_extrinsic_entry(
    configured: str,
    calibration_dir: Path,
    *,
    robot_model: str | None = None,
    fallback_to_default: bool = False,
) -> Path:
    """Resolve an absolute file path, relative extrinsics path, or bare camera name."""
    path = Path(configured).expanduser()
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        camera = path.stem if path.suffix.lower() in (".yaml", ".yml") else configured
        if path.suffix.lower() not in (".yaml", ".yml"):
            resolved = resolve_extrinsic_path(
                calibration_dir,
                camera,
                robot_model=robot_model,
                fallback_to_default=fallback_to_default,
            )
            if resolved is None:
                raise FileNotFoundError(
                    f"Missing camera extrinsic for {configured!r} under "
                    f"{calibration_dir / 'extrinsics'}"
                )
            return resolved
        local = check_contained_calibration_file(
            calibration_dir, "extrinsics", calibration_dir / "extrinsics" / path, label="Extrinsic"
        )
        if local is not None:
            return local
        if fallback_to_default and path.suffix.lower() == ".yaml":
            fallback = resolve_extrinsic_path(
                calibration_dir,
                camera,
                robot_model=robot_model,
                fallback_to_default=True,
            )
            if fallback is not None:
                return fallback
        return (calibration_dir / "extrinsics" / path).resolve()
    local = check_contained_calibration_file(
        calibration_dir, "extrinsics", calibration_dir / "extrinsics" / path, label="Extrinsic"
    )
    if local is not None:
        return local
    extrinsics_root = (calibration_dir / "extrinsics").resolve()
    candidate = (extrinsics_root / path).resolve()
    if not candidate.is_relative_to(extrinsics_root):
        raise ValueError(f"Relative extrinsic path escapes calibration_dir: {configured}")
    return candidate


class CameraExtrinsicsNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("alohamini_camera_extrinsics", **kwargs)
        self.declare_parameter("extrinsics_csv", "")
        self.declare_parameter("allow_candidate", False)
        self.declare_parameter("calibration_dir", str(WorkspacePaths().calibration / "cameras"))
        self.declare_parameter("robot_model", "alohamini2pro")
        self.declare_parameter(
            "use_model_defaults", "auto", ParameterDescriptor(dynamic_typing=True)
        )
        paths = [
            value.strip()
            for value in str(self.get_parameter("extrinsics_csv").value).split(",")
            if value.strip()
        ]
        allow_candidate = bool(self.get_parameter("allow_candidate").value)
        calibration_dir = Path(str(self.get_parameter("calibration_dir").value)).expanduser()
        if not calibration_dir.is_absolute():
            raise ValueError("calibration_dir must be absolute")
        robot_model, fallback_to_default = resolve_use_model_defaults(
            self.get_parameter("use_model_defaults").value,
            calibration_dir,
            str(self.get_parameter("robot_model").value),
        )
        broadcaster = StaticTransformBroadcaster(self)
        transforms = []
        parents = {}
        for configured in paths:
            path = resolve_extrinsic_entry(
                configured,
                calibration_dir,
                robot_model=robot_model,
                fallback_to_default=fallback_to_default,
            )
            parent, child, xyz, quaternion = load_extrinsic(path, allow_candidate=allow_candidate)
            if child in parents:
                raise ValueError(f"duplicate optical TF child: {child}")
            parents[child] = parent
            chain = {child}
            while parent in parents:
                if parent in chain:
                    raise ValueError("camera extrinsics form a TF cycle")
                chain.add(parent)
                parent = parents[parent]
            message = TransformStamped()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = parents[child]
            message.child_frame_id = child
            message.transform.translation.x = float(xyz[0])
            message.transform.translation.y = float(xyz[1])
            message.transform.translation.z = float(xyz[2])
            message.transform.rotation.x = float(quaternion[0])
            message.transform.rotation.y = float(quaternion[1])
            message.transform.rotation.z = float(quaternion[2])
            message.transform.rotation.w = float(quaternion[3])
            transforms.append(message)
        if transforms:
            broadcaster.sendTransform(transforms)
        self._broadcaster = broadcaster
        self.get_logger().info(f"Published {len(transforms)} calibrated camera transforms")


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = CameraExtrinsicsNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
