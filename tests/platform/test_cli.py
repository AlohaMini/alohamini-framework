import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alohamini.cli import main
from alohamini.errors import ResponseTimeoutError
from alohamini.protocol import HostSnapshot
from tests.support import state_payload


class CliTests(unittest.TestCase):
    def test_sim_selects_the_installed_environment(self):
        from alohamini.simulation.cli import EMBODICHAIN_ENV, run_in_simulator, simulator_python

        with tempfile.TemporaryDirectory() as home, patch.dict(
            os.environ, {"HOME": home, "ALOHAMINI_EMBODICHAIN_PYTHON": ""}
        ):
            current = EMBODICHAIN_ENV.expanduser() / "bin" / "python"
            previous = Path(home) / ".venvs" / "embodichain" / "bin" / "python"
            with self.assertRaisesRegex(RuntimeError, "ALOHAMINI_EMBODICHAIN_PYTHON"):
                run_in_simulator("alohamini_embodichain.cli", ["demo", "reach"])
            for entry in (previous, current):
                entry.parent.mkdir(parents=True)
                entry.touch()
            self.assertEqual(simulator_python(), previous)
            (current.parent / "embodichain").touch()
            self.assertEqual(simulator_python(), current)
            os.environ["ALOHAMINI_EMBODICHAIN_PYTHON"] = str(previous)
            self.assertEqual(simulator_python(), previous)

    def test_sim_delegates_to_isolated_python_and_returns_its_status(self):
        with tempfile.TemporaryDirectory() as directory:
            env_root = Path(directory) / "sim env"
            python = env_root / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch(mode=0o755)
            (env_root / "pyvenv.cfg").touch()
            with (
                patch.dict(os.environ, {"ALOHAMINI_EMBODICHAIN_PYTHON": str(python)}),
                patch("alohamini.simulation.cli.subprocess.run") as run,
            ):
                run.return_value.returncode = 7
                args = ["gensim", "scene", "generate", "--image", "a photo.png"]
                self.assertEqual(main(["sim", *args]), 7)
                self.assertEqual(
                    run.call_args.args[0],
                    [str(python), "-I", "-m", "alohamini_embodichain.cli", *args],
                )
                env = run.call_args.kwargs["env"]
                self.assertEqual(env["VIRTUAL_ENV"], str(env_root))
                self.assertEqual(env["PATH"].split(os.pathsep)[0], str(python.parent))
                self.assertNotIn("PYTHONPATH", env)

    def test_preview_can_create_check_and_reset_a_new_users_vulkan_preference(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "alohamini" / "rerun.json"
            driver = Path(directory) / "driver.json"
            driver.write_text("{}", encoding="utf-8")
            expected = {"vulkan_driver_file": str(driver)}
            output = io.StringIO()
            with (
                patch.dict(os.environ, {"XDG_CONFIG_HOME": directory}),
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(output),
            ):
                self.assertEqual(main(["preview"]), 0)
                self.assertIn("automatic", output.getvalue())
                self.assertFalse(config.exists())
                self.assertEqual(main(["preview", "--vulkan-driver-file", str(driver)]), 0)
                self.assertEqual(json.loads(config.read_text()), expected)
                output.seek(0)
                output.truncate()
                self.assertEqual(main(["preview"]), 0)
                self.assertIn(str(driver), output.getvalue())
                self.assertEqual(main(["preview", "--vulkan-driver-file", "bad.json"]), 1)
                self.assertEqual(json.loads(config.read_text()), expected)
                self.assertEqual(main(["preview", "--reset"]), 0)
                self.assertFalse(config.exists())

    def test_preview_intel_checks_hardware_and_finds_native_mesa_driver(self):
        from alohamini.apps import preview_config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "alohamini/rerun.json"
            vendor = root / "drm/renderD128/device/vendor"
            vendor.parent.mkdir(parents=True)
            manifests = root / "vulkan/icd.d"
            manifests.mkdir(parents=True)
            good = manifests / "intel_icd.x86_64.json"
            good.write_text('{"ICD":{"library_path":"libvulkan_intel.so"}}')
            (manifests / "intel_hasvk_icd.json").write_text(
                '{"ICD":{"library_path":"libvulkan_intel_hasvk.so"}}'
            )
            (manifests / "intel_icd.json").write_text(
                '{"ICD":{"library_path":"libvulkan_intel.so","library_arch":"32"}}'
            )
            with (
                patch.dict(os.environ, {"XDG_CONFIG_HOME": directory}),
                patch.object(preview_config, "_DRM_ROOT", root / "drm"),
                patch.object(preview_config, "_vulkan_manifest_dirs", return_value=[manifests]),
                patch.object(preview_config.platform, "machine", return_value="x86_64"),
                patch.object(preview_config.sys, "platform", "linux"),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                vendor.write_text("0x10de\n")
                self.assertEqual(main(["preview", "--intel"]), 1)
                self.assertFalse(config.exists())
                vendor.write_text("0x8086\n")
                self.assertEqual(main(["preview", "--intel"]), 0)
                expected = {"vulkan_driver_file": str(good)}
                self.assertEqual(json.loads(config.read_text()), expected)
                good.unlink()
                self.assertEqual(main(["preview", "--intel"]), 1)
                self.assertEqual(json.loads(config.read_text()), expected)

    def test_dataset_format_name_preserves_existing_export_commands(self):
        for options in ([], ["--format", "alohamini"], ["--format", "native"]):
            with (
                patch("alohamini.datasets.tools.export_dataset") as export,
                patch("alohamini.datasets.tools.print_report"),
            ):
                export.return_value = {"valid": True, "warnings": 0}
                self.assertEqual(
                    main(["dataset", "export", "/input", "--output", "/output", *options]), 0
                )
                export.assert_called_once_with("/input", "/output", recover=False)

    def test_record_accepts_25_fps_and_preview_with_both_fps_names(self):
        for option in ("--fps", "--dataset.fps"):
            with patch("alohamini.apps.recording.record") as record:
                self.assertEqual(
                    main(
                        [
                            "record",
                            "--dataset",
                            "test",
                            "--task",
                            "pick",
                            "--host",
                            "192.168.8.55",
                            "--robot_model",
                            "alohamini2pro",
                            option,
                            "25",
                            "--display_data",
                        ]
                    ),
                    0,
                )
            self.assertEqual(record.call_args.kwargs["fps"], 25)
            self.assertTrue(record.call_args.kwargs["display_data"])

    def test_record_entry_keeps_familiar_names_without_hub_upload(self):
        with patch("alohamini.apps.recording.record") as record:
            self.assertEqual(
                main(
                    [
                        "record",
                        "--dataset.repo_id",
                        "test",
                        "--dataset.single_task",
                        "pick",
                        "--robot.remote_ip",
                        "192.168.8.161",
                        "--robot.robot_model",
                        "alohamini2pro",
                        "--teleop.id",
                        "am_leader_bi",
                        "--dataset.episode_time_s",
                        "8",
                        "--dataset.reset_time_s",
                        "3",
                        "--profile_timing",
                    ]
                ),
                0,
            )
        args = record.call_args.kwargs
        self.assertEqual((args["dataset_name"], args["task"], args["fps"]), ("test", "pick", 30))
        self.assertEqual((args["episode_time_s"], args["reset_time_s"]), (8, 3))
        self.assertTrue(args["profile_timing"])
        self.assertIsNone(args["video_encoding_workers"])
        self.assertNotIn("push_to_hub", args)

    def test_local_calibration_entry_selects_explicit_device_and_model(self):
        for target in ("leader", "robot"):
            for model in ("alohamini2", "alohamini2pro", "alohamini2edu"):
                with patch("alohamini.calibration.procedure.calibrate") as calibrate:
                    self.assertEqual(
                        main(["calibrate", target, "--robot_model", model, "--id", "test"]), 0
                    )
                    self.assertEqual(calibrate.call_args.kwargs["target"], target)
                    self.assertEqual(calibrate.call_args.kwargs["robot_model"], model)
                    self.assertEqual(calibrate.call_args.kwargs["device_id"], "test")
                    self.assertNotIn("rehome", calibrate.call_args.kwargs)

    def test_range_sweep_entries_are_removed(self):
        for args in (["arms"], ["robot", "--rehome"]):
            with patch("alohamini.calibration.procedure.calibrate") as calibrate:
                with self.assertRaises(SystemExit):
                    main(["calibrate", *args, "--robot_model", "alohamini2pro"])
                calibrate.assert_not_called()

    def test_host_accepts_both_edu_front_cameras(self):
        with (
            patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
            patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
            patch("alohamini.runtime.startup.open_host") as open_host,
        ):
            self.assertEqual(
                main([
                    "host", "--robot_model", "alohamini2edu", "--cameras",
                    "forward_left", "forward_right",
                ]),
                0,
            )
        cameras = open_host.call_args.kwargs["cameras"]
        self.assertEqual(set(cameras), {"forward_left", "forward_right"})
        for name, config in cameras.items():
            self.assertEqual(config.device, f"/dev/am_camera_{name}")

    def test_host_distinguishes_model_defaults_from_explicit_no_cameras(self):
        for options, expected in (([], None), (["--cameras"], {})):
            with (
                patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
                patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
                patch("alohamini.runtime.startup.open_host") as open_host,
            ):
                self.assertEqual(main(["host", "--robot_model", "alohamini2edu", *options]), 0)
                self.assertEqual(open_host.call_args.kwargs["cameras"], expected)

    def test_host_mjpeg_is_enabled_by_default_and_can_be_disabled(self):
        for options, expected in (
            ([], True), (["--camera-mjpeg"], True), (["--no-camera-mjpeg"], False),
        ):
            with (
                patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
                patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
                patch("alohamini.runtime.startup.open_host") as open_host,
            ):
                self.assertEqual(main(["host", "--robot_model", "alohamini2pro", *options]), 0)
                self.assertIs(open_host.call_args.kwargs["camera_mjpeg"], expected)

    def test_host_selects_realsense_only_with_explicit_role_and_serial(self):
        args = ["host", "--robot_model", "alohamini2pro"]
        with (
            patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
            patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
            patch("alohamini.runtime.startup.open_host") as open_host,
        ):
            self.assertEqual(main(args + ["--cameras", "forward_d435i"]), 1)
            self.assertEqual(main(args + ["--realsense-serial", "123456"]), 1)
            self.assertEqual(main(args + ["--realsense-depth"]), 1)
            self.assertEqual(main(args + ["--realsense-imu"]), 1)
            self.assertEqual(main(args + ["--rgbd-fps", "10"]), 1)
            open_host.assert_not_called()
            self.assertEqual(main(args + [
                "--cameras", "forward_d435i", "wrist_right", "--realsense-serial", "123456",
            ]), 0)
        cameras = open_host.call_args.kwargs["cameras"]
        self.assertEqual(cameras["forward_d435i"].realsense_serial, "123456")
        self.assertIsNone(cameras["forward_d435i"].device)
        self.assertEqual(cameras["wrist_right"].device, "/dev/am_camera_wrist_right")
        self.assertIsNone(cameras["wrist_right"].realsense_serial)
        self.assertFalse(cameras["forward_d435i"].realsense_depth)
        with (
            patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
            patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
            patch("alohamini.runtime.startup.open_host") as open_host,
        ):
            self.assertEqual(main(args + [
                "--cameras", "forward_d435i", "--realsense-serial", "123456",
                "--realsense-depth", "--realsense-imu", "--rgbd-fps", "10",
            ]), 0)
            self.assertTrue(open_host.call_args.kwargs["cameras"]["forward_d435i"].realsense_imu)
            self.assertEqual(open_host.call_args.kwargs["cameras"]["forward_d435i"].rgbd_fps, 10)

    def test_host_right_arm_pid_and_gravity_are_independent(self):
        for options, expected in (
            ([], ("default", False)),
            (["--right-arm-pid", "tuned"], ("tuned", False)),
            (["--right-arm-gravity"], ("default", True)),
            (["--right-arm-pid", "tuned", "--right-arm-gravity"], ("tuned", True)),
        ):
            with (
                patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
                patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
                patch("alohamini.runtime.startup.open_host") as open_host,
            ):
                self.assertEqual(main(["host", "--robot_model", "alohamini2pro", *options]), 0)
                kwargs = open_host.call_args.kwargs
                self.assertEqual((kwargs["right_arm_pid"], kwargs["right_arm_gravity"]), expected)

    def test_teleoperation_accepts_existing_cli_names_with_optional_profile(self):
        for profile in ([], ["--teleop.arm_profile", "am-leader-6dof"]):
            with patch("alohamini.apps.teleoperation.teleoperate") as teleoperate:
                self.assertEqual(
                    main(
                        [
                            "teleoperate",
                            "--robot.remote_ip",
                            "192.168.8.161",
                            "--robot.robot_model",
                            "alohamini2pro",
                            "--teleop.id",
                            "am_leader_bi",
                            *profile,
                        ]
                    ),
                    0,
                )
                self.assertEqual(teleoperate.call_args.args, ("192.168.8.161", "alohamini2pro"))
                options = teleoperate.call_args.kwargs
                self.assertEqual(options["leader_id"], "am_leader_bi")
                self.assertEqual(options["arm_profile"], "am-leader-6dof" if profile else None)
                self.assertEqual((options["fps"], options["camera_fps"]), (50, 30))
                self.assertFalse(options["no_robot"] or options["no_preview"])

    def test_no_robot_debug_entry_does_not_require_a_host_address(self):
        with patch("alohamini.apps.teleoperation.teleoperate") as teleoperate:
            self.assertEqual(
                main(
                    [
                        "teleoperate",
                        "--robot_model",
                        "alohamini2pro",
                        "--no_robot",
                        "--no_leader",
                        "--no_preview",
                    ]
                ),
                0,
            )
            for option in ("no_robot", "no_leader", "no_preview"):
                self.assertTrue(teleoperate.call_args.kwargs[option])

    def test_host_profile_flag_retains_optional_boolean_and_alias(self):
        for option, enabled in (
            ([], False),
            (["--profile_timing"], True),
            (["--profile_timing", "true"], True),
            (["--profile-timing", "false"], False),
        ):
            with (
                patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
                patch("alohamini.discovery.load_identity", return_value=SimpleNamespace(device_id="test-device")),
                patch("alohamini.runtime.startup.open_host") as open_host,
                patch("alohamini.cli.logging.info"),
            ):
                self.assertEqual(main(["host", "--robot_model", "alohamini2pro", *option]), 0)
                open_host.return_value.run.assert_called_once_with(profile_timing=enabled)

    def test_host_does_not_publish_or_remove_device_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.dict(os.environ, {"ALOHAMINI_WORKSPACE": directory}),
                patch("alohamini.environment.runtime_environment", contextlib.nullcontext),
                patch("alohamini.runtime.startup.open_host") as host,
                patch("alohamini.discovery.advertise_robot", side_effect=AssertionError("Host 不应管理广播")),
            ):
                self.assertEqual(main(["host", "--robot_model", "alohamini2pro"]), 0)
                host.return_value.run.assert_called_once()
                self.assertEqual(len(host.call_args.kwargs["device_id"]), 36)

    def test_paths_is_local_only_and_reports_all_storage_directories(self):
        with (
            patch.dict(os.environ, {"ALOHAMINI_WORKSPACE": "/mnt/robot-workspace"}),
            patch("alohamini.cli.HostClient") as client,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(["paths"]), 0)
        client.assert_not_called()
        paths = json.loads(output.getvalue())
        self.assertEqual(paths.pop("root"), "/mnt/robot-workspace")
        self.assertEqual(set(paths), {"calibration", "datasets", "runs", "incoming", "logs"})
        for name, location in paths.items():
            self.assertEqual(location, f"/mnt/robot-workspace/{name}")

    def test_prints_state_json_and_closes_client(self):
        snapshot = HostSnapshot(state_payload(), {}, 1, 1.02)
        with patch("alohamini.cli.HostClient") as client:
            client.return_value.__enter__.return_value.read.return_value = snapshot
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(["inspect", "--host", "127.0.0.1", "--model", "alohamini2pro"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue()), state_payload())
            client.return_value.__exit__.assert_called_once()

    def test_timeout_is_an_error_not_an_empty_success(self):
        with patch("alohamini.cli.HostClient") as client:
            client.return_value.__enter__.return_value.read.side_effect = ResponseTimeoutError(
                "timeout"
            )
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = main(["inspect", "--host", "127.0.0.1"])
            self.assertEqual(code, 1)
            self.assertEqual(output.getvalue(), "")
            self.assertIn("timeout", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
