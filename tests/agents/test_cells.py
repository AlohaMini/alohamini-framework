"""Tool feedback for platform programs and Fast-RUA rollouts."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alohamini.agents import cells
from alohamini.agents.types import CameraView


@pytest.mark.parametrize(
    "failure,expected",
    [
        (cells.NotExecuted, "NotExecuted"),
        (ValueError, "ValueError"),
        (PermissionError, "RobotError"),
        (type("Dropped", (ValueError,), {}), "RobotError"),
        (RuntimeError, None),
        (TimeoutError, None),
    ],
)
def test_cell_only_forwards_recognized_tool_failures(failure, expected):
    channel = cells.Cells(Mock(side_effect=failure("refused")))
    channel._read = Mock(
        side_effect=[{"call": "state", "args": [], "kwargs": {}}, {"output": "", "error": None}]
    )
    channel._send = Mock()
    if expected is None:
        with pytest.raises(failure, match="refused"):
            channel.run("robot.state()")
        channel._send.assert_called_once_with("robot.state()")
    else:
        channel.run("robot.state()")
        channel._send.assert_called_with({"error": "refused", "error_type": expected})


@pytest.mark.skipif(
    not os.getenv("ALOHAMINI_FAST_RUA_SOURCE"), reason="requires the Fast-RUA harness"
)
def test_grpo_cells_catch_official_exceptions_and_abort_on_disconnect(monkeypatch, tmp_path):
    source = Path(os.environ["ALOHAMINI_FAST_RUA_SOURCE"])
    monkeypatch.syspath_prepend(str(source / "src"))
    monkeypatch.syspath_prepend(str(source / "harness/src"))
    from alohamini.agents.fast_rua.training.embodichain import EmbodiChainEnv, EpisodeLost

    monkeypatch.setenv("RUA_HARNESS_ROOT", str(source / "harness"))
    monkeypatch.setenv("RUA_HARNESS_RECORDS", str(tmp_path))
    monkeypatch.setenv("RUA_HARNESS_RL_MAX_TURNS", "12")
    monkeypatch.setenv("RUA_HARNESS_RL_BUDGET_S", "60")
    monkeypatch.delenv("RUA_HARNESS_SAM3_URL", raising=False)
    failures = (
        cells.NotExecuted,
        cells.NotFound,
        cells.Blocked,
        cells.Dropped,
        cells.RobotError,
        ValueError,
        TypeError,
    )
    robot = SimpleNamespace(
        action_contract=lambda: {"control_fps": 30},
        cameras=lambda: {"head": CameraView(np.zeros((48, 64, 3), dtype=np.uint8))},
        describe=lambda: "Test robot",
        state=lambda: {"step": 0, "right": {"xyz": [0, 0, 0]}},
        verdict=lambda: {"success": False},
        wait=Mock(side_effect=[kind("refused") for kind in failures] + [TimeoutError("lost")]),
    )
    monkeypatch.setitem(
        sys.modules, "alohamini_embodichain", SimpleNamespace(TASKS={"reach": "test"})
    )
    monkeypatch.setitem(
        sys.modules,
        "alohamini_embodichain.agent",
        SimpleNamespace(Backend=Mock(return_value=nullcontext(robot))),
    )
    env = EmbodiChainEnv("reach", 7)
    env.open()
    try:
        for kind in failures:
            code = (
                f"try:\n    robot.wait(1)\nexcept {kind.__name__} as exc:\n    print('caught', exc)"
            )
            result = env.step({"name": "python", "arguments": {"code": code}})
            assert result["content"][0]["text"].startswith("caught refused")
            assert not result["done"]
        assert not env.session.errors
        with pytest.raises(EpisodeLost):
            env.step({"name": "python", "arguments": {"code": "robot.wait(1)"}})
        assert env.terminal
    finally:
        env.close()


def test_native_cell_state_results_and_exceptions(monkeypatch):
    monkeypatch.setitem(sys.modules, "rua_harness", None)
    unknown = cells.NotFound("no mask")
    image = np.full((5, 7, 3), 3, dtype=np.uint8)
    block = dict(
        id=1,
        label="blue",
        found=True,
        center=[0.1, 0.2, 0.3],
        top=0.32,
        grip_yaw=None,
        on="table",
        size=[0.04] * 3,
        round=True,
        warning="One view.",
        views=["head"],
        masks={"head": {"id": 2, "cam": "head"}},
    )
    results = {
        "image": image,
        "state": {"left": {"holding": False}, "right": {"holding": True}, "step": 4},
        "task": {"instruction": "reach"},
        "measure": block,
        "things": [block],
        "goto": dict(
            arm="left",
            dry_run=True,
            reachable=False,
            target=block["center"],
            target_angles=[90, 0, 0],
            reason="no IK",
        ),
        "gripper": dict(arm="left", width_m=0.03, opening=0.4, holding=True),
    }

    moves, grips = [], []

    def dispatch(name, args, kwargs):
        if name == "goto":
            moves.append(kwargs)
        if name == "gripper":
            grips.append(kwargs)
        if name == "find":
            raise unknown
        if name == "home":
            raise cells.NotExecuted("movement refused")
        if name == "wait":
            raise TimeoutError("lost")
        return results[name]

    with cells.Cells(dispatch) as worker:
        assert worker.run(
            "assert robot.state('left') == robot.state().left\n"
            "assert not robot.state('left').holding and robot.state('right').holding\n"
            "assert robot.state().step == 4"
        ) == ("", None)
        assert "ValueError" in worker.run("robot.state('top')")[1]
        output, error = worker.run(
            "im = robot.image(); assert im.shape == (5, 7, 3) and im.mean() == 3\n"
            "assert robot.task.instruction == 'reach'\n"
            "item = robot.measure('blue'); item"
        )
        assert error is None
        assert "One view." in output
        assert worker.run("item.grip_yaw is None and item.round") == ("True\n", None)
        output, error = worker.run(
            "assert [m.id for m in item.masks + robot.things[0].masks] == [2, 2]\n"
            "print(robot.goto('left', np.array(item.center), dry_run=True))\n"
            "robot.gripper('left', 'close')"
        )
        assert error is None
        assert "no IK" in output and "holding" in output
        results["goto"].update(
            dry_run=False,
            moved=True,
            reached=True,
            blocked=False,
            at=block["center"],
            angles=[89.99, -0.1, 0],
            steps=25,
            path="line",
            err_mm=0.2,
            err_deg=0.02,
        )
        assert worker.run("robot.goto('left', item.center).steps") == ("25\n", None)
        for held in (None, False):
            results["gripper"].update(holding=held, goal=0.25, grasp_width_m=0.025)
            code = "g=robot.gripper('left','close',grasp_width_m=0.025); print(g.holding)"
            assert worker.run(code) == (f"{held}\n", None)
            assert grips[-1]["grasp_width_m"] == 0.025
        protrusion = dict(center=[0.1, 0.2, 0.31], width_m=0.025)
        results["measure"] = dict(block, protrusion=protrusion)
        results["goto"].update(grasp_center=protrusion["center"], dropped=True)
        output, error = worker.run(
            "thing = robot.measure('blue'); print(thing)\n"
            "p = thing.protrusion\n"
            "robot.goto('left', p.center, grasp_width_m=p.width_m, require_holding=True)"
        )
        assert error is None
        assert moves[-1]["grasp_width_m"] == 0.025 and moves[-1]["require_holding"] is True
        assert "protrusion" in output and "0.025" in output
        assert "grasp_center" in output and "dropped" in output
        assert worker.run(
            "try:\n    robot.find(text='red')\nexcept NotFound as exc:\n    print(exc)"
        ) == ("no mask\n", None)
        assert worker.run(
            "try:\n    robot.home()\nexcept ValueError:\n    pass\n"
            "except RobotError as exc:\n    print(type(exc).__name__)"
        ) == ("NotExecuted\n", None)
        assert worker.run("item.id + 1") == ("2\n", None)
        with pytest.raises(TimeoutError, match="lost"):
            worker.run("robot.wait(1)")


def test_native_cell_exception_transcripts():
    with cells.Cells(Mock(side_effect=cells.NotExecuted("motion refused"))) as worker:
        worker.run("def move():\n    robot.home()")
        assert worker.run("print(42)\nmove()") == (
            "42\n",
            "Traceback (cell lines):\n"
            "  line 2:  move()\n"
            "  line 2:  robot.home()\n"
            "NotExecuted: motion refused",
        )
        assert worker.run("assert False")[1] == (
            "Traceback (cell lines):\n  line 1:  assert False\nAssertionError"
        )
        assert worker.run("def bad(:")[1] == (
            '  File "<cell 4>", line 1\n    def bad(:\n            ^\nSyntaxError: invalid syntax'
        )


def test_native_cell_limits_and_private_workspace():
    with cells.Cells(Mock()) as worker:
        assert "ImportError" in worker.run("import socket")[1]
        assert worker.run("with open('tmp', 'w') as f: f.write('payload')") == ("", None)
        assert worker.run("open('tmp').read()") == ("'payload'\n", None)
        assert "File too large" in worker.run("open('tmp','wb').write(b'x' * (2 << 20))")[1]
        assert worker.run("print('a' * 25000)") == ("a" * 16000, None)
    with cells.Cells(Mock()) as worker:
        assert "FileNotFoundError" in worker.run("open('tmp').read()")[1]


def test_kernel_restricts_files_and_network(tmp_path):
    """Exercise kernel controls independently of the cell's Python import and open guards."""
    import subprocess

    target = tmp_path / "outside"
    target.write_text("private")
    workspace = tmp_path / "inside"
    workspace.mkdir()
    cmd = """
import os, socket, sys
sys.path.insert(0, sys.argv[1])
from alohamini.agents.sandbox import confine
confine()
for attempt in (lambda: socket.socket(), lambda: os.open('../outside', os.O_RDONLY)):
    try:
        attempt()
    except PermissionError:
        continue
    raise AssertionError("Missing kernel restriction")
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", cmd, str(Path(cells.__file__).resolve().parents[2])],
        check=True,
        cwd=workspace,
        timeout=30,
        env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )


def test_worker_refuses_to_start_without_isolation(monkeypatch):
    import json
    import socket

    from alohamini.agents import _worker

    monkeypatch.setattr(_worker, "confine", Mock(side_effect=OSError("guard unavailable")))
    monkeypatch.setattr(_worker.signal, "signal", Mock())
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(2)
        monkeypatch.setattr(sys, "argv", ["_worker.py", str(child.detach())])
        assert _worker.main() == 1
        response = json.loads(parent.recv(512))
        assert not response.get("ready")
        assert "guard unavailable" in response["error"]


def test_cell_exceptions_are_single_source_of_truth():
    from alohamini.agents import _cell_robot

    for name in ("RobotError", "NotExecuted", "NotFound", "Blocked", "Dropped"):
        assert getattr(cells, name) is getattr(_cell_robot, name)
        assert not issubclass(getattr(cells, name), ValueError)


def test_local_cells_fallback_runs_trusted_program_without_landlock():
    image = np.full((4, 6, 3), 7, dtype=np.uint8)
    calls = []

    def dispatch(name, args, kwargs):
        calls.append((name, args, kwargs))
        if name == "image":
            return image
        if name == "state":
            return {"lift_m": 0.3, "left": {"xyz": [0.4, 0.2, 0.8]}}
        if name == "move_arms":
            return {"dry_run": kwargs.get("dry_run", False), "executed": not kwargs.get("dry_run")}
        if name == "set_lift":
            return {"lift_m": args[0]}
        if name == "move_base":
            return {"base_vel": list(args)}
        if name == "find":
            raise cells.NotFound("no mask")
        if name == "home":
            raise cells.NotExecuted("blocked")
        if name == "wait":
            raise PermissionError("read-only")
        raise ValueError("bad call")

    with cells.LocalCells(dispatch) as worker:
        out, err = worker.run(
            "im = robot.image(); assert im.shape == (4, 6, 3)\n"
            "assert robot.state().lift_m == 0.3\n"
            "assert robot.move_arms({'left': {'xyz': [0.3, 0.2, 0.5]}}, dry_run=True).dry_run\n"
            "assert not robot.move_arms({'left': {'xyz': [0.3, 0.2, 0.5]}}).dry_run\n"
            "assert robot.set_lift(0.4).lift_m == 0.4\n"
            "assert robot.move_base(0.1, 0.0, 15.0, duration_s=0.2).base_vel == [0.1, 0.0, 15.0]\n"
            "try:\n"
            "    robot.home()\n"
            "except ValueError:\n"
            "    raise AssertionError('NotExecuted must not match ValueError')\n"
            "except NotExecuted as exc:\n"
            "    print('caught', exc)\n"
            "try:\n"
            "    robot.find(text='red')\n"
            "except ValueError:\n"
            "    raise AssertionError('NotFound must not match ValueError')\n"
            "except NotFound as exc:\n"
            "    print('found', exc)\n"
            "try:\n"
            "    robot.wait(1)\n"
            "except RobotError as exc:\n"
            "    print('perm', exc)\n"
        )
        assert out == "caught blocked\nfound no mask\nperm read-only\n" and err is None
        _, err = worker.run("robot.home()")
        assert "NotExecuted: blocked" in err
        move_calls = [kw for n, _, kw in calls if n == "move_arms"]
        assert move_calls == [{"seconds": 1.0, "dry_run": True}, {"seconds": 1.0}]


def test_robot_tools_respects_backend_supports_tool_capability():
    from types import SimpleNamespace

    from alohamini.agents.mcp_server import AlohaMiniMcpServer
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.vision import Vision

    def _make_backend(allow_lift):
        backend = SimpleNamespace(
            set_lift=lambda height_m, *, seconds=None, dry_run=False: {"lift_m": height_m},
            move_arms=lambda poses, seconds=1.0, *, dry_run=False: {},
            state=lambda: {"step": 0},
            describe=lambda: "demo",
            cameras=lambda: {},
            action_contract=lambda: {"frame": "world", "control_fps": 30},
        )
        if allow_lift is not None:
            backend.supports_tool = lambda name: allow_lift if name == "set_lift" else True
        return backend

    for allow_lift, expected in ((None, True), (True, True), (False, False)):
        tools = RobotTools(_make_backend(allow_lift), Vision(), "test")
        assert ("set_lift" in tools.handlers) is expected
        assert "move_arms" in tools.handlers
        server = AlohaMiniMcpServer(tools, backend_name="embodichain", allow_motion=True)
        listed = {
            t["name"]
            for t in server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"][
                "tools"
            ]
        }
        assert ("set_lift" in listed) is expected
