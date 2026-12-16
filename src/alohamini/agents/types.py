"""Data shared by interactive simulators and the native Host."""

import numpy as np

from alohamini.perception.projection import CameraView as CameraView
from alohamini.simulation.frames import rotation_rpy


def tcp_rotation(pitch, yaw, roll):
    """Dual-arm Fast-RUA convention, degrees. At yaw zero, the fingers close along X."""
    return rotation_rpy(np.deg2rad([roll, pitch, 90.0 + yaw]))
