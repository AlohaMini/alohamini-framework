import contextlib
import io
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.datasets.test_dataset import metadata
from tests.robots.test_teleoperation import snapshot

from alohamini.apps.recording import RecordingKeyboard, record, record_loop
from alohamini.apps.teleoperation import LiftHeightEntry
from alohamini.datasets.record import motor_feedback_features, state_names
from alohamini.errors import ResponseTimeoutError
from alohamini.schema import CommandIdentity


class RecordingLoopTests(unittest.TestCase):
    def test_skipped_send_does_not_record_an_unsent_action(self):
        self.client.send_command.side_effect = None
        self.client.send_command.return_value = None
        self.run_loop()
        self.assertGreater(self.client.send_command.call_count, 1)
        self.assertEqual(self.frames, [])
        self.assertIsNone(self.stop_call.args[2])

    def setUp(self):
        self.clock = SimpleNamespace(now=0.0, count=0)
        self.client = Mock(client_id="client")
        self.keyboard = Mock(
            events=dict(exit_early=False, rerecord_episode=False, stop_recording=False)
        )
        self.keyboard.read.return_value = {"w"}
        self.leader = Mock()
        names = state_names("alohamini2pro")
        feature = {"names": names, "dtype": "float32"}
        self.dataset = Mock(
            cameras=("forward",),
            queue_overflows=0,
            features={
                "observation.state": feature,
                "action": feature,
                **motor_feedback_features(names),
            },
        )
        self.frames, self.calls, self.requests = [], [], []
        self.dataset.add_frame.side_effect = lambda *args: (
            self.frames.append(deepcopy(args)) or True
        )
        self.meta = metadata()
        self.client.read_recording.side_effect = self.read
        self.client.send_command.side_effect = self.send
        self.leader.read.side_effect = self.input

    def read(self, include_images=False):
        self.requests.append(include_images)
        self.calls.append("read")
        result = snapshot()
        result.payload["_robot_metadata"] = deepcopy(self.meta)
        result.payload["arm_left_shoulder_pan.pos"] = float(self.clock.count)
        result.payload["_host_timing"] = {
            "state_sample_started_monotonic_s": 100 + self.clock.now,
            "state_sample_finished_monotonic_s": 100 + self.clock.now,
            "camera_capture_monotonic_s": {"forward": 100 + self.clock.now / 10}
            if include_images
            else {},
        }
        result.payload["_motor_feedback"] = {
            "version": 1,
            "motors": {
                "arm_left_shoulder_pan": {
                    "current_raw": self.clock.count + 10,
                    "sample_started_s": 100 + self.clock.now,
                    "sample_finished_s": 100 + self.clock.now,
                }
            },
        }
        result.images = {"forward": b"jpeg"} if include_images else {}
        self.clock.count += 1
        return result

    def input(self, units):
        self.calls.append("input")
        return {key: self.clock.count + 20.0 for key in units}

    def send(self, *_args, **_kwargs):
        self.calls.append("send")
        return CommandIdentity("client", self.clock.count, "session", 0)

    def run_loop(self, duration=0.1, fps=30, *, on_frame=None, lift_entry=None):
        def sleep(seconds):
            self.clock.now += seconds

        with (
            patch("time.perf_counter", side_effect=lambda: self.clock.now),
            patch("time.monotonic", side_effect=lambda: self.clock.now),
            patch("time.sleep", side_effect=sleep),
            patch("alohamini.apps.recording.stop_owned_robot") as stop,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                record_loop(
                    self.client,
                    "alohamini2pro",
                    self.leader,
                    self.keyboard,
                    fps=fps,
                    duration_s=duration,
                    metadata=self.meta,
                    dataset=self.dataset,
                    on_frame=on_frame,
                    lift_entry=lift_entry,
                )
            finally:
                self.stop_call = stop.call_args

    def test_queued_images_are_consumed_even_when_next_request_is_state_only(self):
        def read(*, include_images=False):
            # The ordered client returns an earlier camera request, while the
            # recorder schedules a state-only request for a later cycle.
            result = self.read(include_images=True)
            return result

        self.client.read_recording.side_effect = read
        self.run_loop()
        self.assertEqual(len(self.frames), 5)
        self.assertTrue(
            any(
                not call.kwargs["include_images"]
                for call in self.client.read_recording.call_args_list
            )
        )
        self.client.prefetch.assert_not_called()

    def test_lift_key_reversal_and_release_follow_the_submitted_command(self):
        self.dataset.label_keyboard_lift = True
        self.dataset.keyboard_lift_method = "release_endpoint_v2"
        self.keyboard.read.side_effect = lambda: (
            {"u"} if self.clock.now < 0.06 else {"j"} if self.clock.now < 0.12 else set()
        )
        self.run_loop(duration=0.22)
        markers = [record["keyboard_lift"] for _, _, record in self.frames]
        up, down, idle = (
            [m["start"] for m in markers if m["direction"] == sign] for sign in (1, -1, 0)
        )
        self.assertTrue(up and down and idle)
        self.assertGreater(down[0], up[-1])
        self.assertEqual(set(idle), set(down))
        for values, _, record in self.frames:
            i = self.dataset.features["action"]["names"].index("lift_axis.height_mm")
            self.assertEqual(values["action"][i], record["requested_action"]["lift_axis.height_mm"])

    def test_lift_release_after_last_camera_frame_is_recorded(self):
        self.dataset.label_keyboard_lift = True
        self.dataset.keyboard_lift_method = "release_endpoint_v2"
        self.keyboard.read.side_effect = lambda: {"u"} if self.clock.now < 0.04 else set()
        self.run_loop(duration=0.18, fps=1)
        self.assertEqual(len(self.frames), 1)
        marker = self.frames[0][2]["keyboard_lift"]
        self.assertEqual(marker["direction"], 1)
        self.dataset.event.assert_any_call(
            {"type": "keyboard_lift_endpoint", "start": marker["start"],
             "height_mm": marker["measured_mm"]}
        )

    def test_typed_lift_target_survives_save_between_manual_presses(self):
        import pyarrow.parquet as pq

        from alohamini.datasets.record import LocalDataset

        self.meta = metadata(())
        entry = LiftHeightEntry()
        self.keyboard = RecordingKeyboard(entry)
        self.keyboard._listener = Mock(is_alive=Mock(return_value=True))
        # Start a manual segment, enter a target, then take over manually and end the episode.
        sequence = {1: ["u"], 2: [], 3: ["h", "3", "0", "0", "enter"], 7: ["j"], 10: ["right"]}

        def input_with_keys(units):
            i = self.clock.count
            if i == 2:
                self.keyboard.update("u", False)
            if i == 8:
                self.keyboard.update("j", False)
            for key in sequence.get(i, []):
                self.keyboard.update(key, True)
                if key not in ("u", "j"):
                    self.keyboard.update(key, False)
            return self.input(units)

        self.leader.read.side_effect = input_with_keys
        with tempfile.TemporaryDirectory() as tmp, contextlib.closing(
            LocalDataset(Path(tmp) / "data", fps=30, task="lift", robot_metadata=self.meta,
                         label_keyboard_lift=True)
        ) as dataset:
            self.dataset = dataset
            dataset.begin_episode()
            self.run_loop(duration=0.5, lift_entry=entry)
            dataset.save_episode()
            table = pq.read_table(next((dataset.root / "data").rglob("*.parquet")))
            lift = dataset.names.index("lift_axis.height_mm")
            heights = [row[lift] for row in table["action"].to_pylist()]
            self.assertEqual(heights, [100, 300, 300, 300, 100])
            self.assertEqual([row[lift] for row in table["observation.state"].to_pylist()],
                             [100] * len(heights))

    def test_camera_cleanup_failure_still_attempts_owned_stop(self):
        def camera_mode(enabled):
            if not enabled:
                raise ConnectionError("camera cleanup failed")

        self.client.set_recording_cameras.side_effect = camera_mode
        with self.assertRaisesRegex(ConnectionError, "camera cleanup failed"):
            self.run_loop()
        self.assertIsNotNone(self.stop_call)
        self.assertEqual(self.stop_call.args[2].sequence, self.clock.count)

    def test_camera_cleanup_failure_preserves_leader_error_and_attempts_owned_stop(self):
        failure = ConnectionError("leader USB write timed out")

        def input_or_error(units):
            if self.client.send_command.called:
                raise failure
            return self.input(units)

        def camera_mode(enabled):
            if not enabled:
                raise ConnectionError("camera cleanup failed")

        self.leader.read.side_effect = input_or_error
        self.client.set_recording_cameras.side_effect = camera_mode
        with self.assertLogs(level="WARNING") as logs, self.assertRaises(ConnectionError) as caught:
            self.run_loop()
        self.assertIs(caught.exception, failure)
        self.assertIn("camera cleanup failed", " ".join(logs.output))
        self.assertIsNotNone(self.stop_call)
        self.assertEqual(self.stop_call.args[2].sequence, 1)

    def test_image_aligned_old_state_uses_current_subsequent_action_and_matching_feedback(self):
        self.keyboard.read.return_value = {"w", "x", "d"}
        self.run_loop()
        self.assertEqual(self.calls, ["read", "input", "send"] * 5)
        self.assertEqual(len(self.frames), 3)
        value, images, log = self.frames[1]
        self.assertEqual(value["observation.state"][0], 0.0)
        self.assertEqual(value["action"][0], 23.0)
        for name, speed in (("x.vel", 0.20), ("y.vel", -0.20), ("theta.vel", -60)):
            dim = self.dataset.features["action"]["names"].index(name)
            self.assertEqual(self.client.send_command.call_args_list[2].args[0][name], speed)
            self.assertEqual(value["action"][dim], speed)
            self.assertEqual(log["requested_action"][name], speed)
        self.assertEqual(value["observation.motor_current_raw"][0], 10.0)
        self.assertEqual(value["motor_feedback.current_raw_valid"][0], 1.0)
        self.assertEqual(log["host_timing"]["state_sample_monotonic_s"], 100)
        self.assertEqual(images, {"forward": b"jpeg"})
        timing = log["client_timing"]
        self.assertLessEqual(
            timing["observation_received_monotonic_s"], timing["action_sample_started_monotonic_s"]
        )
        self.assertEqual(log["issued_command"]["sequence"], 3)
        self.assertEqual(self.requests, [True, False, True, False, True])
        self.client.set_recording_cameras.assert_any_call(True)
        self.assertFalse(self.client.set_recording_cameras.call_args.args[0])
        self.assertEqual(self.stop_call.args[-1].sequence, 5)

    def test_brief_timeout_reads_new_input_without_recording_cached_frames(self):
        attempts = []

        def read(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 2:
                raise ResponseTimeoutError("temporary")
            return self.read(**kwargs)

        self.client.read_recording.side_effect = read
        self.run_loop()
        self.assertEqual(len(attempts), 5)
        self.assertEqual(
            self.calls, ["read", "input", "send", "input", "send"] + ["read", "input", "send"] * 3
        )
        self.assertEqual(self.client.send_command.call_count, 5)
        self.assertTrue(attempts[2]["include_images"])
        events = [call.args[0]["type"] for call in self.dataset.event.call_args_list]
        self.assertEqual(events, ["response_timeout", "response_recovered"])

    def test_timeout_never_resumes_into_another_host_session(self):
        attempts = 0

        def read(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise ResponseTimeoutError("temporary")
            result = self.read(**kwargs)
            if attempts >= 3:
                result.payload["_safety"]["host_session_id"] = "restarted"
            return result

        self.client.read_recording.side_effect = read
        with self.assertRaisesRegex(RuntimeError, "session or control lease changed"):
            self.run_loop()
        self.assertEqual(self.client.send_command.call_count, 2)

    def test_own_watchdog_stop_resumes_recording_with_new_input_and_state_history(self):
        attempts = 0

        def read(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise ResponseTimeoutError("temporary")
            result = self.read(**kwargs)
            result.payload["_safety"].update(
                control_owner="client" if attempts == 1 or attempts > 3 else None,
                phase="ready" if attempts == 3 else "active",
                control_epoch=0 if attempts == 1 else 1,
                watchdog_events=0 if attempts == 1 else 1,
                watchdog_active=attempts == 3,
                joint_hold_events=0,
            )
            return result

        def send(action, *, based_on):
            self.calls.append("send")
            return CommandIdentity(
                "client", self.clock.count, "session", based_on.payload["_safety"]["control_epoch"]
            )

        self.client.read_recording.side_effect = read
        self.client.send_command.side_effect = send
        self.run_loop()
        self.assertEqual(
            self.calls, ["read", "input", "send", "input", "send"] + ["read", "input", "send"] * 3
        )
        events = [call.args[0]["type"] for call in self.dataset.event.call_args_list]
        self.assertEqual(events, ["response_timeout", "watchdog_recovered", "response_recovered"])
        for _frame, _images, log in self.frames:
            self.assertEqual(log["safety"]["control_epoch"], log["issued_command"]["control_epoch"])

    def test_deadline_during_observation_does_not_read_or_send_post_task_target(self):
        def late(**kwargs):
            result = self.read(**kwargs)
            self.clock.now = 0.2
            return result

        self.client.read_recording.side_effect = late
        self.run_loop()
        self.assertEqual(self.calls, ["read"])
        self.assertFalse(self.frames)

    def test_leader_delay_over_250ms_preserves_real_sample_and_timestamps(self):
        self.dataset.cameras = ()
        self.meta["cameras"] = []

        def delayed(units):
            action = self.input(units)
            if self.clock.count == 1:
                self.clock.now += 0.26
            return action

        self.leader.read.side_effect = delayed
        self.run_loop(0.32)
        self.assertEqual(self.calls[:3], ["read", "input", "send"])
        self.assertTrue(self.frames)
        frame, _, log = self.frames[0]
        self.assertEqual(frame["action"][0], 21)
        self.assertEqual(log["client_timing"]["action_sample_finished_monotonic_s"], 0.26)
        self.client.read_recording.assert_any_call(include_images=False)

    def test_missing_camera_stalls_only_capture_then_recovers_without_cached_images(self):
        def delayed(**kwargs):
            result = self.read(**kwargs)
            if self.clock.now < 1.1:
                result.images = {}
                result.payload["_host_timing"]["camera_capture_monotonic_s"] = {}
            else:
                result.payload["_host_timing"]["camera_capture_monotonic_s"] = (
                    {"forward": 100 + self.clock.now} if kwargs["include_images"] else {}
                )
            return result

        self.client.read_recording.side_effect = delayed
        self.run_loop(1.4)
        self.assertGreater(self.client.send_command.call_count, 60)
        self.assertGreater(len(self.frames), 0)
        events = [call.args[0]["type"] for call in self.dataset.event.call_args_list]
        self.assertEqual(events, ["capture_wait", "capture_recovered"])

    def test_host_restart_stops_and_does_not_pair_across_sessions(self):
        def restart(**kwargs):
            result = self.read(**kwargs)
            if self.clock.count >= 3:
                result.payload["_safety"]["host_session_id"] = "restarted"
            return result

        self.client.read_recording.side_effect = restart
        with self.assertRaisesRegex(RuntimeError, "lease changed"):
            self.run_loop()
        self.assertEqual(self.client.send_command.call_count, 2)
        self.assertEqual(self.stop_call.args[-1].sequence, 2)

    def test_contact_hold_is_recorded_but_does_not_block_retreat_control(self):
        original = self.read

        def contact(**kwargs):
            result = original(**kwargs)
            result.payload["_safety"]["joint_holds"] = {"arm_left_shoulder_pan": 0}
            return result

        self.client.read_recording.side_effect = contact
        self.run_loop()
        self.assertEqual(self.client.send_command.call_count, 5)
        self.assertTrue(self.frames[0][2]["safety"]["joint_holds"])

    def test_invalid_feedback_pauses_capture_and_control_then_recovers(self):
        def intermittent(**kwargs):
            result = self.read(**kwargs)
            result.payload["_safety"]["feedback_valid"] = self.clock.count != 2
            return result

        self.client.read_recording.side_effect = intermittent
        self.run_loop()
        self.assertEqual(self.client.send_command.call_count, 4)
        self.assertTrue(self.frames)
        self.assertTrue(all(log["safety"]["feedback_valid"] for _, _, log in self.frames))

    def test_state_only_sampling_keeps_nominal_fps_and_has_no_camera_requests(self):
        self.dataset.cameras = ()
        self.meta["cameras"] = []
        self.run_loop()
        self.assertEqual(len(self.frames), 3)
        self.assertFalse(any(self.requests))
        self.assertTrue(all(not images for _, images, _ in self.frames))

    def test_25_fps_requests_do_not_reduce_control_rate(self):
        self.run_loop(duration=0.12, fps=25)
        self.assertEqual(self.client.send_command.call_count, 6)
        self.assertEqual(self.requests, [True, False, True, False, True, False])
        self.assertEqual(len(self.frames), 3)

    def test_slow_preview_does_not_block_capture_or_change_recorded_images(self):
        from alohamini.apps import visualization

        entered, release, rendered_latest = threading.Event(), threading.Event(), threading.Event()
        rendered = []

        def render(sample, _action):
            rendered.append(sample.payload["arm_left_shoulder_pan.pos"])
            if len(rendered) == 1:
                entered.set()
                release.wait(2)
            else:
                rendered_latest.set()

        with patch.object(visualization, "log_snapshot", side_effect=render):
            with visualization.TeleopPreview(None, "alohamini2pro", fps=30) as worker:
                try:
                    worker.submit(snapshot(), {})
                    self.assertTrue(entered.wait(1))
                    self.run_loop(on_frame=worker.submit)
                    self.assertEqual(self.client.send_command.call_count, 5)
                    self.assertEqual(len(self.frames), 3)
                    self.assertTrue(
                        all(images == {"forward": b"jpeg"} for _, images, _ in self.frames)
                    )
                    self.assertEqual(len(rendered), 1)
                    release.set()
                    self.assertTrue(rendered_latest.wait(1))
                finally:
                    release.set()
            self.assertFalse(worker._thread.is_alive())
        self.assertEqual(len(rendered), 2)

    def test_reset_preview_uses_state_only_requests(self):
        self.dataset = None
        preview = Mock()
        self.run_loop(on_frame=preview)
        self.assertEqual(self.client.send_command.call_count, 5)
        self.assertEqual(preview.call_count, 5)
        self.assertFalse(any(self.requests))
        self.assertTrue(all(not call.args[0].images for call in preview.call_args_list))


class RecordingEntryTests(unittest.TestCase):
    def test_recording_and_reset_share_async_preview_and_close_it_before_viewer(self):
        client = Mock(client_id="client")
        initial = snapshot()
        initial.payload["_robot_metadata"] = metadata()
        client.connect_control.return_value = initial
        client.__enter__ = Mock(return_value=client)
        events = []
        client.__exit__ = Mock(side_effect=lambda *_: events.append("client"))
        keyboard = RecordingKeyboard()
        dataset = Mock(num_episodes=0, submitted=3, saved=3, last_save_timings={})
        dataset.save_episode.side_effect = lambda: setattr(dataset, "num_episodes", 1)
        dataset.close.side_effect = lambda: events.append("dataset")
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("alohamini.apps.recording.BimanualLeader") as leader,
                patch("alohamini.apps.recording.RecordingKeyboard") as keys,
                patch("alohamini.apps.recording.HostClient", return_value=client),
                patch("alohamini.datasets.record.LocalDataset", return_value=dataset),
                patch("alohamini.apps.recording.record_loop") as loop,
                patch("alohamini.apps.visualization.TeleopPreview") as preview,
                patch("alohamini.apps.visualization.init_rerun"),
                patch(
                    "alohamini.apps.visualization.shutdown_rerun",
                    new=lambda *_: events.append("viewer"),
                ),
                patch(
                    "alohamini.apps.visualization.log_snapshot",
                    side_effect=AssertionError("recording must not render synchronously"),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                keys.return_value.__enter__.return_value = keyboard
                leader.return_value.__exit__.side_effect = lambda *_: events.append("leader")
                preview.return_value.__exit__.side_effect = lambda *_: events.append("preview")
                record(
                    "pi",
                    "alohamini2pro",
                    dataset_name="test",
                    task="pick",
                    root=Path(directory) / "capture",
                    display_data=True,
                    reset_time_s=0.1,
                )
                preview.assert_called_once_with("pi", "alohamini2pro", fps=30)
                self.assertEqual(loop.call_count, 2)
                callback = preview.return_value.__enter__.return_value.submit
                self.assertTrue(
                    all(call.kwargs["on_frame"] == callback for call in loop.call_args_list)
                )
                self.assertEqual(events, ["preview", "viewer", "leader", "client", "dataset"])

    def test_leader_calibration_cancel_does_not_create_dataset_or_start_keyboard(self):
        client = Mock(client_id="client")
        client.connect_control.return_value = snapshot()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("alohamini.apps.recording.BimanualLeader") as leader,
                patch("alohamini.apps.recording.RecordingKeyboard") as keyboard,
                patch("alohamini.apps.recording.HostClient", return_value=client),
                patch("alohamini.datasets.record.LocalDataset") as dataset,
                patch("alohamini.apps.recording.record_loop") as loop,
            ):
                leader.return_value.__enter__.side_effect = InterruptedError(
                    "Calibration cancelled"
                )
                with self.assertRaises(InterruptedError):
                    record(
                        "pi",
                        "alohamini2pro",
                        dataset_name="test",
                        task="pick",
                        root=Path(directory) / "capture",
                    )
                dataset.assert_not_called()
                keyboard.assert_not_called()
                loop.assert_not_called()
                client.__exit__.assert_called_once()

    def test_dataset_metadata_is_refreshed_after_leader_calibration(self):
        initial, fresh = snapshot(), snapshot()
        initial.payload["_robot_metadata"] = metadata()
        fresh.payload["_robot_metadata"] = deepcopy(metadata())
        fresh.payload["_robot_metadata"]["motors"]["arm_left_elbow_flex"]["homing_offset"] = 123
        client = Mock(client_id="client")
        client.connect_control.side_effect = [initial, fresh]
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        keyboard = RecordingKeyboard()
        keyboard.events["stop_recording"] = True
        dataset = Mock(num_episodes=0)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("alohamini.apps.recording.BimanualLeader") as leader,
                patch("alohamini.apps.recording.RecordingKeyboard") as keys,
                patch("alohamini.apps.recording.HostClient", return_value=client),
                patch("alohamini.datasets.record.LocalDataset", return_value=dataset) as create,
            ):
                keys.return_value.__enter__.return_value = keyboard

                def after_setup(*args, **kwargs):
                    leader.return_value.__enter__.assert_called_once()
                    self.assertEqual(client.connect_control.call_count, 2)
                    return dataset

                create.side_effect = after_setup
                record(
                    "pi",
                    "alohamini2pro",
                    dataset_name="test",
                    task="pick",
                    root=Path(directory) / "capture",
                )
                self.assertEqual(
                    create.call_args.kwargs["robot_metadata"], fresh.payload["_robot_metadata"]
                )

    def test_recording_does_not_generate_duplicate_preview_videos(self):
        client = Mock(client_id="client")
        initial = snapshot()
        initial.payload["_robot_metadata"] = metadata()
        client.connect_control.return_value = initial
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        keyboard = RecordingKeyboard()
        dataset = Mock(
            num_episodes=0, submitted=3, saved=3, cameras=("forward",), last_save_timings={}
        )
        dataset.save_episode.side_effect = lambda: setattr(dataset, "num_episodes", 1)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("alohamini.apps.recording.BimanualLeader") as leader,
                patch("alohamini.apps.recording.RecordingKeyboard") as keyboard_class,
                patch("alohamini.apps.recording.HostClient", return_value=client),
                patch("alohamini.datasets.record.LocalDataset", return_value=dataset),
                patch("alohamini.apps.recording.record_loop"),
                patch("alohamini.datasets.video.generate_previews") as preview,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                keyboard_class.return_value.__enter__.return_value = keyboard

                record(
                    "127.0.0.1",
                    "alohamini2pro",
                    dataset_name="test",
                    task="pick",
                    root=Path(directory) / "capture",
                    reset_time_s=0,
                )
                preview.assert_not_called()
                dataset.close.assert_called_once()
                leader.return_value.__exit__.assert_called_once()
                client.__exit__.assert_called_once()

    def test_interrupt_preserves_partial_data_after_device_cleanup(self):
        client = Mock(client_id="client")
        initial = snapshot()
        initial.payload["_robot_metadata"] = metadata()
        client.connect_control.return_value = initial
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        keyboard = RecordingKeyboard()
        dataset = Mock(num_episodes=0, close=Mock(side_effect=OSError("disk failed")))
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("alohamini.apps.recording.BimanualLeader") as leader,
                patch("alohamini.apps.recording.RecordingKeyboard") as keyboard_class,
                patch("alohamini.apps.recording.HostClient", return_value=client),
                patch("alohamini.datasets.record.LocalDataset", return_value=dataset),
                patch("alohamini.apps.recording.record_loop", side_effect=KeyboardInterrupt),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                keyboard_class.return_value.__enter__.return_value = keyboard
                with self.assertLogs(level="ERROR"), self.assertRaises(KeyboardInterrupt):
                    record(
                        "127.0.0.1",
                        "alohamini2pro",
                        dataset_name="test",
                        task="pick",
                        root=Path(directory) / "capture",
                    )
                dataset.begin_episode.assert_called_once()
                dataset.close.assert_called_once()
                leader.return_value.__exit__.assert_called_once()
                client.__exit__.assert_called_once()

    def test_recording_keys_preserve_movement_keys_and_episode_controls(self):
        keyboard = RecordingKeyboard()
        keyboard.update("w", True)
        with contextlib.redirect_stdout(io.StringIO()):
            keyboard.update("r", True)
            self.assertEqual(keyboard.output_epoch, 1)
            self.assertTrue(keyboard.events["exit_early"] and keyboard.events["rerecord_episode"])
            self.assertIn("w", keyboard._pressed)
            keyboard.update("esc", True)
            self.assertEqual(keyboard.output_epoch, 2)
        self.assertTrue(keyboard.events["stop_recording"])
        self.assertFalse(keyboard._pressed)

    def test_recording_panel_formats_fixed_status_and_suppresses_while_lift_entry_active(self):
        from alohamini.apps.recording import format_recording_panel
        from alohamini.apps.teleoperation import LiftHeightEntry

        snap = snapshot()
        snap.payload["lift_axis.height_mm"] = 123.4
        snap.payload["_host_timing"] = {
            "state_sample_monotonic_s": 100.0,
            "camera_capture_monotonic_s": {},
        }
        snap.payload["_safety"]["currents_ma"] = {"arm_left_shoulder_lift": -520.0}
        snap.payload["_safety"]["joint_holds"] = {"arm_left_elbow_flex": 0.1}
        snap.payload["_safety"]["gripper_holds"] = {}
        lines = format_recording_panel(
            "RECORD",
            2,
            45,
            fps=30,
            is_recording=True,
            total_episodes=5,
            actual_control_hz=49.8,
            actual_fps=29.8,
            frames=120,
            payload=snap.payload,
            fresh=True,
            robot_state="ok",
            timing_line="obs 1.2 | teleop 0.4 | send 0.2 | write 0.5 | loop 20.0 ms",
            include_keys_hint=True,
        )
        self.assertEqual(len(lines), 5)
        self.assertEqual(
            lines[0], "AlohaMini Record  [RECORD]  Ep 2/5  |  00:45 left  |  120 frames"
        )
        # Control rate and capture rate stay on their own dedicated single line.
        self.assertIn("Rate   loop  49.8/50 Hz  |  save  29.8/30 FPS", lines[1])
        self.assertNotIn("lift", lines[1])
        self.assertIn("Body   lift 123.4 mm", lines[2])
        self.assertIn("hold 1 arm", lines[2])
        self.assertIn("peak L.lift -520mA", lines[2])
        self.assertIn("Time   obs 1.2", lines[3])
        self.assertIn("-> end ep", lines[4])

        # Reset phase keeps single-line control rate without capture FPS or frame count.
        reset_lines = format_recording_panel(
            "RESET",
            2,
            8,
            fps=30,
            is_recording=False,
            total_episodes=5,
            actual_control_hz=50.0,
            payload=snap.payload,
            fresh=True,
            include_keys_hint=True,
        )
        self.assertEqual(len(reset_lines), 4)
        self.assertEqual(reset_lines[0], "AlohaMini Record  [RESET]  Ep 2/5  |  00:08 left")
        self.assertEqual(reset_lines[1].strip(), "Rate   loop  50.0/50 Hz")

        # Pressing "h" during record_loop activates LiftHeightEntry and suppresses
        # both countdown and non-TTY [PC TIMING] output while the prompt is active.
        entry = LiftHeightEntry()
        client = Mock(client_id="client")
        client.send_command.return_value = CommandIdentity("client", 1, "session", 0)
        leader = Mock()
        leader.read.return_value = {}
        keyboard = RecordingKeyboard(entry)
        keyboard._listener = Mock(is_alive=Mock(return_value=True))
        clock = [0.0]
        reads = [0]

        def advance():
            clock[0] += 0.05
            return clock[0]

        def read_with_prompt(include_images=False):
            reads[0] += 1
            if reads[0] == 2:
                entry.press("h")
            return snap

        client.read_recording.side_effect = read_with_prompt
        with (
            patch("alohamini.apps.recording.time.perf_counter", side_effect=advance),
            patch("alohamini.apps.recording.time.sleep"),
            patch("alohamini.apps.recording.stop_owned_robot"),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            record_loop(
                client,
                "alohamini2pro",
                leader,
                keyboard,
                fps=30,
                duration_s=3.0,
                metadata=snap.payload["_robot_metadata"],
                profile_timing=True,
                lift_entry=entry,
            )
        self.assertGreaterEqual(reads[0], 4)
        text = out.getvalue()
        prompt_index = text.index("Lift height (0–600 mm)")
        self.assertNotIn("[RESET", text[prompt_index:])
        self.assertNotIn("[PC TIMING", text[prompt_index:])

    def test_record_loop_interactive_tty_updates_in_place_and_suspends_on_warning(self):
        import os

        class FakeTTY(io.StringIO):
            def __init__(self):
                super().__init__()
                self.writes: list[str] = []

            def isatty(self):
                return True

            def write(self, s):
                self.writes.append(s)
                return super().write(s)

        snap = snapshot()
        snap.payload["lift_axis.height_mm"] = 150.0
        snap.payload["_host_timing"] = {
            "state_sample_monotonic_s": 100.0,
            "camera_capture_monotonic_s": {},
        }
        snap.payload["_safety"]["currents_ma"] = {"arm_right_elbow_flex": 310.0}
        entry = LiftHeightEntry()
        client = Mock(client_id="client")
        client.send_command.return_value = CommandIdentity("client", 1, "session", 0)
        leader = Mock()
        leader.read.return_value = {}
        keyboard = RecordingKeyboard(entry)
        keyboard._listener = Mock(is_alive=Mock(return_value=True))
        clock = [0.0]
        reads = [0]

        def advance():
            clock[0] += 0.02
            return clock[0]

        def read_with_events(include_images=False):
            reads[0] += 1
            if reads[0] == 5:
                raise ResponseTimeoutError("late")
            if reads[0] == 14:
                # Completed lift entry increments output_epoch and must suspend the panel.
                entry.press("h")
                entry.press("2")
                entry.press("0")
                entry.press("enter")
            return snap

        client.read_recording.side_effect = read_with_events
        tty_out = FakeTTY()
        with (
            patch.dict(os.environ, {"TERM": "xterm-256color", "NO_COLOR": "1"}, clear=False),
            patch("alohamini.apps.recording.time.perf_counter", side_effect=advance),
            patch("alohamini.apps.recording.time.sleep"),
            patch("alohamini.apps.recording.stop_owned_robot"),
            patch("alohamini.apps.recording.suppress_terminal_echo") as echo_mock,
            contextlib.redirect_stdout(tty_out),
            self.assertLogs(level="WARNING"),
        ):
            record_loop(
                client,
                "alohamini2pro",
                leader,
                keyboard,
                fps=30,
                duration_s=4.5,
                metadata=snap.payload["_robot_metadata"],
                episode_number=1,
                total_episodes=3,
                profile_timing=True,
                lift_entry=entry,
            )
        echo_mock.assert_called_once()
        self.assertGreaterEqual(reads[0], 15)
        rendered = tty_out.getvalue()
        self.assertIn("AlohaMini Record  [RESET]  Ep 1/3", rendered)
        self.assertIn("Rate   loop", rendered)
        self.assertIn("Time   obs", rendered)
        self.assertNotIn("[PC TIMING", rendered)
        panel_writes = [chunk for chunk in tty_out.writes if "AlohaMini Record" in chunk]
        self.assertGreaterEqual(len(panel_writes), 4)
        # In-place cursor-up overwrites occur on steady ticks.
        self.assertTrue(
            any(chunk.startswith(("\033[4A\r", "\033[5A\r")) for chunk in panel_writes)
        )
        # Initial render + warning suspend + LiftHeightEntry output_epoch suspend => >= 3 fresh.
        fresh_renders = [
            chunk for chunk in panel_writes if not chunk.startswith(("\033[4A\r", "\033[5A\r"))
        ]
        self.assertGreaterEqual(len(fresh_renders), 3)

        # Resume computes global total_episodes = existing + remaining (never Ep 11/5).
        resume_client = Mock(client_id="client")
        resume_client.__enter__ = Mock(return_value=resume_client)
        resume_client.__exit__ = Mock(return_value=False)
        resume_client.connect_control.return_value = snap
        resume_kbd = Mock(events=dict(exit_early=False, rerecord_episode=False, stop_recording=False))
        resume_ds = Mock(num_episodes=10, submitted=10, saved=10)

        def save_ep():
            resume_ds.num_episodes += 1

        resume_ds.save_episode.side_effect = save_ep
        seen_totals: list[tuple[int, int]] = []

        def fake_loop(*_args, **kwargs):
            seen_totals.append((kwargs["episode_number"], kwargs["total_episodes"]))

        with tempfile.TemporaryDirectory() as directory:
            target_root = Path(directory) / "resume_ds"
            target_root.mkdir()
            with (
                patch("alohamini.fixed.recording_config", return_value=(None, ())),
                patch("alohamini.apps.recording.BimanualLeader"),
                patch("alohamini.apps.recording.RecordingKeyboard") as kbd_cls,
                patch("alohamini.apps.recording.HostClient", return_value=resume_client),
                patch("alohamini.datasets.record.LocalDataset", return_value=resume_ds),
                patch("alohamini.datasets.record.preserve_dataset"),
                patch("alohamini.apps.recording.record_loop", side_effect=fake_loop),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                kbd_cls.return_value.__enter__.return_value = resume_kbd
                record(
                    "127.0.0.1",
                    "alohamini2pro",
                    dataset_name="resume_ds",
                    task="pick",
                    root=target_root,
                    num_episodes=2,
                    reset_time_s=0,
                    resume=True,
                )
        self.assertEqual(seen_totals, [(11, 12), (12, 12)])

    def test_invalid_settings_fail_before_opening_leaders(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("alohamini.apps.recording.BimanualLeader") as leader:
                for options in (
                    {"fps": 60},
                    {"episode_time_s": 0},
                    {"task": ""},
                    {"num_episodes": 0},
                ):
                    with self.assertRaises(ValueError):
                        record(
                            "127.0.0.1",
                            "alohamini2pro",
                            **{
                                "dataset_name": "test",
                                "task": "pick",
                                "root": Path(directory) / "new",
                                **options,
                            },
                        )
                leader.assert_not_called()
