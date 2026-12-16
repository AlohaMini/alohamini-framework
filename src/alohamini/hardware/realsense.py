"""Single-owner RealSense capture. Depth stays in the sensor's original grid."""

from collections import deque
from contextlib import ExitStack
from threading import Lock

from alohamini.perception.rgbd import MAX_RGBD_SKEW_MS, Calibration, DepthFrame, Intrinsics


def _lens(stream):
    intr = stream.as_video_stream_profile().get_intrinsics()
    return Intrinsics(
        intr.width,
        intr.height,
        intr.fx,
        intr.fy,
        intr.ppx,
        intr.ppy,
        str(intr.model).split(".")[-1],
        tuple(intr.coeffs),
    )


class RealSenseCapture:
    def __init__(self, config):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "RealSense capture requires pyrealsense2 in the Host environment"
            ) from exc
        self._pipeline = rs.pipeline()
        settings = rs.config()
        settings.enable_device(config.realsense_serial)
        settings.enable_stream(
            rs.stream.color, config.width, config.height, rs.format.bgr8, config.fps
        )
        if config.realsense_depth:
            settings.enable_stream(
                rs.stream.depth, config.width, config.height, rs.format.z16, config.fps
            )
        self._color = self._depth = self._calibration = None
        self._samples = deque(maxlen=128)
        self._lock = Lock()
        with ExitStack() as stack:
            profile = self._pipeline.start(settings)
            stack.callback(self._pipeline.stop)
            if config.realsense_depth:
                color = profile.get_stream(rs.stream.color)
                depth = profile.get_stream(rs.stream.depth)
                extr = depth.get_extrinsics_to(color)
                # SDK rotation is column-major. The wire format is row-major.
                self._calibration = Calibration(
                    config.realsense_serial,
                    profile.get_device().first_depth_sensor().get_depth_scale(),
                    _lens(color),
                    _lens(depth),
                    tuple(extr.rotation[j * 3 + i] for i in range(3) for j in range(3)),
                    tuple(extr.translation),
                )
            if config.realsense_imu:
                self._start_motion(profile.get_device(), rs, stack)
            self._cleanup = stack.pop_all()

    def _start_motion(self, device, rs, stack):
        # A video frameset contains at most one sample per motion stream. Use
        # the independent motion sensor callback to keep samples between images.
        for sensor in device.sensors:
            streams = []
            for kind in (rs.stream.accel, rs.stream.gyro):
                options = [
                    p
                    for p in sensor.profiles
                    if p.stream_type() == kind and p.format() == rs.format.motion_xyz32f
                ]
                if options:
                    streams.append(min(options, key=lambda p: p.fps()))
            if len(streams) == 2:
                sensor.open(streams)
                stack.callback(sensor.close)
                sensor.start(self._motion)
                stack.callback(sensor.stop)
                return
        raise RuntimeError("RealSense device lacks a combined accelerometer and gyroscope")

    def _motion(self, frame):
        vector = frame.as_motion_frame().get_motion_data()
        kind = str(frame.profile.stream_type()).split(".")[-1]
        sample = (kind, frame.get_timestamp(), vector.x, vector.y, vector.z)
        with self._lock:
            self._samples.append((frame.get_frame_timestamp_domain(), sample))

    def read(self):
        import numpy as np

        available, frames = self._pipeline.try_wait_for_frames(200)
        self._color = frames.get_color_frame() if available else None
        self._depth = None
        if not self._color:
            return False, None
        if self._calibration is not None:
            self._depth = frames.get_depth_frame()
        return True, np.asanyarray(self._color.get_data())

    def raw_depth(self):
        import numpy as np

        if not self._depth:
            return None
        domain = self._color.get_frame_timestamp_domain()
        if domain != self._depth.get_frame_timestamp_domain():
            return None
        color_ms = self._color.get_timestamp()
        depth_ms = self._depth.get_timestamp()
        if abs(depth_ms - color_ms) > MAX_RGBD_SKEW_MS:
            return None
        pixels = np.asanyarray(self._depth.get_data())
        lens = self._calibration.depth
        if pixels.dtype != np.uint16 or pixels.shape != (lens.height, lens.width):
            raise ValueError("Invalid RealSense depth grid")
        with self._lock:
            samples = []
            while self._samples and self._samples[0][1][1] <= color_ms:
                clock, sample = self._samples.popleft()
                if clock == domain and color_ms - sample[1] <= 400:
                    samples.append(sample)
        return DepthFrame(
            self._calibration,
            pixels.astype("<u2", copy=False).tobytes(),
            str(domain).split(".")[-1],
            color_ms,
            depth_ms,
            tuple(samples),
        )

    def release(self):
        self._color = self._depth = None
        self._cleanup.close()
