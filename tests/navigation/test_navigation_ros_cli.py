import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from alohamini.navigation import ros_cli as cli


class NavigationCLI(unittest.TestCase):
    def test_supported_colors_and_opt_out(self):
        for words, flags, expected in (
            ("Stop at the PURPLE toy", [], "purple"), ("靠近蓝色玩具", [], "blue"),
            ("寻找绿色目标 green", [], "green"), ("靠近紫色玩具", [], "purple"),
            ("Find the blueberry", [], None), ("blue and green", [], None),
            ("approach blue", ["--no-color-arrival"], None),
            ("blue and green", ["--color","green"], "green"),
        ):
            with self.subTest(words=words, flags=flags):
                args=cli.parser().parse_args(["run","--instruction",words,*flags])
                self.assertEqual(cli.arrival_color(args),expected)

    def test_camera_options_override_only_the_selected_role(self):
        from alohamini.apps.navigation import parser as native_parser
        from alohamini.navigation.configuration import resolve, selected_cameras

        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "navigation.json"
            profile.write_text(
                '{"cameras":{"waypoint":"forward_left","obstacle_grid":["forward_right"]}}'
            )
            for parser in (native_parser(), cli.parser()):
                for action in ("start", "run", "follow"):
                    args = parser.parse_args(
                        [
                            action,
                            "--host",
                            "127.0.0.1",
                            "--instruction",
                            "go",
                            "--obstacle-cameras",
                            "chest",
                            "forward_left",
                        ]
                    )
                    cfg = resolve(
                        profile, "alohamini2pro", action == "follow", cameras=selected_cameras(args)
                    )
                    self.assertEqual(
                        cfg["cameras"],
                        {"waypoint": "forward_left", "obstacle_grid": ["chest", "forward_left"]},
                    )
            args = cli.parser().parse_args(["restart", "--waypoint-camera", "forward_right"])
            script = Path(tmp) / "launch.sh"
            script.write_text('printf "%s" "$ALOHAMINI_VLN_CAMERA_ROLES" > roles.json\n')
            self.assertEqual(cli.execute(args, script), 0)
            from json import loads

            roles = loads((Path(tmp) / "roles.json").read_text())
            cfg = resolve(profile, "alohamini2pro", False, cameras=roles)
            self.assertEqual(
                cfg["cameras"], {"waypoint": "forward_right", "obstacle_grid": ["forward_right"]}
            )
            with self.assertRaisesRegex(ValueError, "distinct"):
                resolve(None, "alohamini2pro", False, cameras={"obstacle_grid": ["chest", "chest"]})

    def test_parser_and_top_level_dispatch(self):
        from alohamini.cli import main
        args = cli.parser().parse_args(["run", "--instruction", "go left"])
        self.assertFalse(args.chair)
        self.assertFalse(args.dry_run)
        self.assertEqual((args.ros_domain, str(args.pi_host), args.color), (181, "192.168.2.2", None))
        with patch.object(cli, "main", return_value=7) as navigate:
            self.assertEqual(main(["navigate", "ros", "run", "--instruction", "go left"]), 7)
            navigate.assert_called_once_with(["run", "--instruction", "go left"])
        for action in ("start", "preflight", "drive", "stop"):
            with self.subTest(action=action), patch.object(cli, "main", return_value=0) as ros:
                self.assertEqual(main(["navigate", "--backend", "ros", action]), 0)
                ros.assert_called_once_with([action], prog="alohamini navigate --backend ros")
        self.assertEqual(str(cli.parser().parse_args(["start", "--host", "127.0.0.1"]).pi_host), "127.0.0.1")
        for action in ("preflight","drive","status","estop","stop","restart","start"):
            self.assertEqual(cli.parser().parse_args([action]).action, action)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux signal and process groups")
    def test_run_cleanup_signals_dry_run_and_nonzero_preflight(self):
        # The real CLI invokes an inert shell in place of the hardware launcher.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"examples/navigation"
            folder.mkdir(parents=True)
            script = folder/"launch.sh"
            script.write_text('echo "$1 $ALOHAMINI_VLN_DRY_RUN $ALOHAMINI_VLN_SESSION_TOKEN $ALOHAMINI_VLN_STOP_TOKEN" >> "$TRACE"\n'
                              'if [[ "$1" == preflight && "$FAIL" == yes ]]; then exit 17; fi\n'
                              'if [[ "$1" == drive ]]; then exec sleep 60; fi\n')
            harness = ("import sys; from pathlib import Path; from alohamini.navigation import ros_cli as cli; "
                       "sys.exit(cli.execute(cli.parser().parse_args(sys.argv[2:]),Path(sys.argv[1])))")
            for idx, sig in enumerate((signal.SIGINT, signal.SIGTERM, None, signal.SIGINT)):
                trace = root/f"trace-{idx}"
                args = ["run", "--instruction", "Go left", "--dry-run", "--chair", "--output-dir", str(root/f"out-{idx}")]
                if idx == 3:
                    profile = Path(__file__).resolve().parents[2]/"models/alohamini2pro/config/navigation/rgb-follow.json"
                    args = ["follow","--instruction","Follow the person in blue","--dry-run",
                            "--config",str(profile),"--output-dir",str(root/f"out-{idx}")]
                with subprocess.Popen([sys.executable,"-c",harness,str(script),*args],
                                      env=dict(os.environ,TRACE=str(trace),FAIL="no" if sig else "yes")) as proc:
                    try:
                        if sig:
                            for _ in range(150):
                                if trace.exists() and "drive true" in trace.read_text():
                                    break
                                time.sleep(.02)
                            else:
                                self.fail("mock drive did not start")
                            proc.send_signal(sig)
                        self.assertEqual(proc.wait(timeout=8),128+sig if sig else 17)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                lines=trace.read_text().splitlines()
                self.assertEqual([s.split()[0] for s in lines],
                                 ["start","preflight","drive","stop"] if sig else ["start","preflight","stop"])
                self.assertEqual(lines[-1].split()[2:], [lines[0].split()[2]]*2)
