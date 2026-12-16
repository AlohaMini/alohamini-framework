import unittest

from examples.navigation.replay_trial import simulate
from alohamini.navigation.state import load_config
from examples.navigation.trial_timeline import Wheel, audit


class TimelineTest(unittest.TestCase):
    def test_injected_faults_on_fixed_replay_clock(self):
        t = 1_795_000_000_000_000_000
        events = [{"seq": i, "decision_ns": t + i*100_000_000, "forward_ns": t + i*100_000_000,
                   "front_path": [[1, 0, 0]]} for i in range(11)]
        wheels = [Wheel(t + i*10_000_000, 0, 0, 0) for i in range(151)]
        for fault, expected in (
            ("wheel_stale", "feedback_stale"), ("reference_stale", "reference_expired_or_future"),
            ("unknown", "insufficient_observed_swept_space"), ("stop", "arrival_evidence_missing_or_invalid")
        ):
            with self.subTest(fault=fault):
                samples, stats = simulate(events, wheels, load_config(), scene="open", injections=[(fault, .3)])
                self.assertGreater(stats["moving_ticks"], 0)
                self.assertIn(expected, stats["reasons"])
                self.assertFalse(any(r["vx_m_s"] or r["vy_m_s"] or r["omega_rad_s"] for r in samples[18:]))
                self.assertTrue(all(r["jitter_s"] == 0 for r in samples))

    def test_nearest_logged_is_not_consumed(self):
        t = 1_795_000_000_000_000_000
        events = [
            {"seq": 0, "decision_ns": t, "forward_ns": t - 200_000_000,
             "chest_ns": t - 250_000_000, "mode": "HOLD", "reason": "wheel_feedback_stale"},
            {"event": "input_timeout", "decision_ns": t + 50_000_000},
        ]
        rows, summary = audit(events, [Wheel(t - 20_000_000, 0, 0, 0), Wheel(t + 1, 0, 0, 0)],
                              camera_ttl_s=.45, feedback_age_s=.12)
        self.assertEqual(summary["other_events"], 1)
        self.assertEqual(rows[0]["wheel_previous_age_ms"], 20.)
        self.assertEqual(rows[0]["wheel_nearest_stamp_ns"], t + 1)
        self.assertIsNone(rows[0]["wheel_consumed_stamp_ns"])
        self.assertEqual(rows[0]["wheel_log_status"], "previous_sample_within_limit")
        rows, _ = audit(events, [Wheel(100, 0, 0, 0)], camera_ttl_s=.45, feedback_age_s=.12)
        self.assertEqual(rows[0]["wheel_log_status"], "timestamps_untrusted")
