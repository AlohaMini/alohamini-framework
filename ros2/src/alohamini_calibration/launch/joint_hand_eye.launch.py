"""Run planning and display with one private, operator-confirmed controller."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(package, name, **options):
    path = Path(get_package_share_directory(package)) / "launch" / name
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)), launch_arguments=options.items()
    )


def calibration_exit(event, context):
    if context.is_shutdown:
        return []
    if event.returncode != 0:
        # An unconditional Shutdown would report success even on a failed solve.
        raise RuntimeError(f"Calibration failed (exit {event.returncode}). See the message above.")
    return [Shutdown(reason="Calibration closed")]


def generate_launch_description():
    package = Path(get_package_share_directory("alohamini_calibration"))
    return LaunchDescription(
        [
            DeclareLaunchArgument("host", description="Framework Host with forward_d435i RGB-D"),
            include("alohamini_description", "description.launch.py", robot_model="alohamini2pro"),
            include(
                "alohamini_moveit_config",
                "move_group.launch.py",
                robot_model="alohamini2pro",
                use_rviz="true",
                allow_trajectory_execution="false",
                moveit_rviz_config=str(package / "config/joint_hand_eye.rviz"),
            ),
            Node(
                package="alohamini_calibration",
                executable="joint_hand_eye",
                arguments=["collect", "--host", LaunchConfiguration("host")],
                output="screen",
                on_exit=calibration_exit,
            ),
        ]
    )
