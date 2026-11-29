"""Exercise startup rollback and the one-command launcher without ROS or hardware."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from alohamini.navigation import ros_cli as cli


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process groups and flock")
class LauncherTests(unittest.TestCase):
    def test_interrupt_loading_then_restart_and_cancel_before_go(self):
        source = Path(__file__).resolve().parents[1] / "ros2/src/alohamini_navigation/vln/launch.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nav = root / "examples/navigation"
            nav.mkdir(parents=True)
            launcher = nav / source.name
            shutil.copyfile(source, launcher)
            (nav / "model_services.sh").write_text(
                'if [[ "$READY" == yes ]]; then\n'
                '  echo "READY host=" > "$ALOHAMINI_VLN_LOG_DIR/lightnav.log"\n'
                '  echo "Metric3D ready" > "$ALOHAMINI_VLN_LOG_DIR/depth.log"\n'
                'fi\nexec sleep 60\n')
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name, body in {
                "ssh": "exit 0", "ss": "exit 0", "nvidia-smi": "exit 0",
                "timeout": 'shift; if [[ "$1" == bash ]]; then exit 0; fi; exec "$@"',
                "ros2": 'echo "$*" >> "$FAKE_ROS_LOG"; if [[ "$1" == service ]]; then echo success=True; fi',
                "python": ('if [[ "$2" == alohamini.navigation.configuration ]]; then\n'
                           '  cp "$4" "$6"; echo "alohamini2edu forward_left,chest"; exit 0\n'
                           'fi\n'
                           'echo "$*" >> "$FAKE_ROS_LOG"\n'
                           'if [[ "$2" == supervisor.py ]]; then\n'
                           '  echo "${3##*/} $ALOHAMINI_VLN_COLOR $ALOHAMINI_VLN_TARGET_ID" >> "$TRACE"; exit 0\n'
                           'fi\nexec sleep 60'),
            }.items():
                path = bin_dir / name
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o755)
            config = root / "config.json"
            config.write_text("{}")
            run = root / "logs"
            run.mkdir()
            (run / "arrival.pid").write_text("99999999 0")
            ros_log = root / "ros.log"
            env = dict(os.environ, ALOHAMINI_WORKSPACE=str(root / "workspace"), CONDA_BASE=tmp, ALOHAMINI_VLN_CONFIG=str(config), ALOHAMINI_VLN_RUN_DIR=str(run),
                       ROS_DOMAIN_ID="181", ALOHAMINI_VLN_COLOR="", ALOHAMINI_VLN_TARGET_ID="", FAKE_ROS_LOG=str(ros_log),
                       PATH=f"{bin_dir}:{os.environ['PATH']}")
            def wait_until(check):
                for _ in range(150):
                    if check():
                        return
                    time.sleep(.03)
                self.fail("timed out waiting for launcher lifecycle transition")

            def assert_clean():
                for file in run.glob("*.pid"):
                    pid, _ = file.read_text().split()
                    wait_until(lambda: not Path(f"/proc/{pid}/cwd").exists())

            cmd = ["bash", str(launcher), "run", "Stop at the doorway."]
            with subprocess.Popen(cmd, env=dict(env, READY="no"), start_new_session=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
                try:
                    wait_until(lambda: (run / "services.pid").is_file()
                               and (run / "services.pid").stat().st_size > 0)
                    os.killpg(proc.pid, signal.SIGINT)
                    output, _ = proc.communicate(timeout=10)
                    self.assertEqual(proc.returncode, 130, output)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            self.assertIn("camera_names:=[forward_left,chest]", ros_log.read_text())
            self.assertIn("expected_robot_model:=alohamini2edu", ros_log.read_text())
            assert_clean()
            self.assertFalse((run / "arrival.pid").exists())
            result = subprocess.run(cmd, env=dict(env, READY="yes"), input="CANCEL\n",
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("Type GO", result.stdout)
            self.assertEqual((run / "instruction").read_text(), cmd[-1])
            self.assertNotIn("data: true", ros_log.read_text())
            self.assertIn("/alohamini_bridge/command_enable", ros_log.read_text())
            assert_clean()
            for op in ("start", "restart", "stop"):
                result=subprocess.run(["bash", str(launcher), op], env=dict(env, READY="yes", ALOHAMINI_VLN_DRY_RUN="true"),
                                      capture_output=True, text=True, timeout=18)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(list(run.glob("*.pid")))
            self.assertNotIn("data: true", ros_log.read_text())

            # Use the real shell profile writer and guard across fresh subprocesses.
            for case, flags in (("explicit",["--color","purple"]), ("inferred",[])):
                trace=root/(case+".trace")
                with self.subTest(case=case), patch.dict(os.environ,dict(env,READY="yes",
                                                          TRACE=str(trace),ALOHAMINI_VLN_TARGET_ID="stale_id")):
                    args=cli.parser().parse_args(["run","--instruction","Approach the purple toy.",
                                                  "--dry-run","--output-dir",str(root/case),*flags])
                    self.assertEqual(cli.execute(args,launcher),0)
                    self.assertEqual((run/"profile").read_text().splitlines()[1:],["purple_toy","purple"])
                    self.assertEqual(trace.read_text().splitlines(),["preflight purple purple_toy",
                                                                     "drive purple purple_toy"])
                    self.assertFalse(list(run.glob("*.pid")))
                    self.assertNotIn("data: true",ros_log.read_text())
