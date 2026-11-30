"""Exposure-clock validation for the Pi camera publisher, independent of ROS and SSH."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

NAVIGATION = Path(__file__).resolve().parents[2] / "ros2/src/alohamini_navigation/vln"
with patch.object(sys, "path", [str(NAVIGATION), *sys.path]):
    from camera_clock import CameraClock
    from clock_probe import assess


def exchanges(offset, rtts):
    epoch = 1_800_000_000_000_000_000
    return [(sent, sent + rtt // 2 + offset, sent + rtt, rtt)
            for i, rtt in enumerate(rtts) for sent in [epoch + i * 30_000_000]]


class CameraClockTest(unittest.TestCase):
    def test_verified_clock_preserves_exposure(self):
        samples = exchanges(800_000, [400_000] * 16)
        clock = CameraClock()
        clock.refresh(samples, 40.)
        capture = samples[-1][1]
        clock.verify(capture, 41., capture + 8_000_000)
        with self.assertRaisesRegex(ValueError, "synchronization"):
            clock.verify(capture, 71., capture + 8_000_000)

    def test_signed_offset_and_probe_failure_invalidate_immediately(self):
        clock = CameraClock()
        for offset in (50_000_000, -50_000_000):
            clock.refresh(exchanges(0, [300_000] * 16), 40.)
            with self.assertRaisesRegex(ValueError, "offset"):
                clock.refresh(exchanges(offset, [300_000] * 16), 41.)
            with self.assertRaisesRegex(ValueError, "synchronization"):
                clock.verify(12, 42., 15)

    def test_frame_age_width_and_inconsistent_samples(self):
        clock = CameraClock()
        samples = exchanges(0, [400_000] * 16)
        clock.refresh(samples, 1.)
        capture = samples[0][1]
        for age in (-1, 250_000_000):
            with self.assertRaisesRegex(ValueError, "capture deadline"):
                clock.verify(capture, 2., capture + age)
        sent, peer, end, elapsed = samples[0]
        samples[0] = (sent, peer + 12_000_000, end, elapsed)
        self.assertIn("intersect", assess(samples)["reason"])
        self.assertIn("uncertainty", assess(exchanges(0, [8_000_000]*16))["reason"])


if __name__ == "__main__":
    unittest.main()
