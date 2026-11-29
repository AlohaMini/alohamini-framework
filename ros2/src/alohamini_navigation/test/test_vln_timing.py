from types import SimpleNamespace
import unittest

from alohamini_navigation.vln_controller import ClockMonitor, yaw_from_quaternion
from alohamini.navigation.state import load_config


class AdapterTest(unittest.TestCase):
    def test_normalizes_unix_stamp(self):
        wall_ns = 1_795_000_000_000_000_000
        clock = ClockMonitor(load_config()["ros_clock"])
        self.assertAlmostEqual(clock.convert(wall_ns - 20_000_000, wall_ns, 300.), 299.98)
        with self.assertRaises(ValueError):
            clock.convert(100_000_000, wall_ns, 300.)
        with self.assertRaises(ValueError):
            clock.convert(wall_ns + 1, wall_ns, 300.)
        with self.assertRaisesRegex(ValueError, "wall_clock_step"):
            clock.convert(wall_ns, wall_ns + 100_000_000, 300.)
        with self.assertRaisesRegex(ValueError, "wall_clock_step"):
            clock.convert(wall_ns, wall_ns, 300.)

    def test_bad_quaternion(self):
        self.assertEqual(yaw_from_quaternion(SimpleNamespace(x=0, y=0, z=0, w=1)), 0.)
        with self.assertRaises(ValueError):
            yaw_from_quaternion(SimpleNamespace(x=0, y=0, z=0, w=0))
