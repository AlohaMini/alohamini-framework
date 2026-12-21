"""Picture selection and Fast-RUA transcript export across multiple decisions."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.agents.runtime import Decision
from alohamini.agents.session import record_episode


def test_byte_limit_preserves_initial_views_and_interrupted_verdict(monkeypatch, tmp_path):
    import alohamini.agents._transcript as transcript

    monkeypatch.setattr(transcript, "_MAX_URL_BYTES", 1)
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    views = {"head": SimpleNamespace(rgb=rgb)}
    tools = SimpleNamespace(views=views, calls=[], pictures=[])
    with (
        pytest.raises(TimeoutError),
        record_episode(tmp_path, {"bench": "host", "agent": "ora"}) as (session, result),
    ):
        session.start("prompt", "test", views, {})
        session.decision(1, Decision(function={"name": "observe", "arguments": "{}"}))
        session.feedback(1, "", "ok", None, tools, {"step": 1})
        messages = session.wire()
        assert messages[1]["content"][-1]["type"] == "image_url"
        assert "picture 2 removed" in messages[-1]["content"][-1]["text"]
        result["success"] = True
        raise TimeoutError("lost host")
    verdict = json.loads((session.records.dir / "result.json").read_text())
    assert verdict["success"] is None and not verdict["infrastructure_valid"]
    assert verdict["end"] == "interrupted" and verdict["error"] == "TimeoutError"


@pytest.mark.parametrize("mode", ["sim", "strict", "host", "truncated", "step_limit"])
def test_official_episode_gateway_and_worker(tmp_path, monkeypatch, mode):
    from collections import Counter
    from contextlib import nullcontext

    pytest.importorskip("rua_harness")
    from rua_harness.runtime.card import system_prompt
    from rua_harness.runtime.episode import TOOLS

    from alohamini.agents import cli
    from alohamini.agents.fast_rua import source_root
    from alohamini.agents.fast_rua.card import PROMPT_DIR
    from alohamini.agents.fast_rua.episode import _Gateway
    from alohamini.agents.types import CameraView

    host = mode == "host"
    limit = 9 if mode == "step_limit" else 2400
    views = {"head": CameraView(np.zeros((24, 32, 3), np.uint8), np.eye(3), np.eye(4))}
    steps = []
    backend = SimpleNamespace(
        action_contract=lambda: {"frame": "world", "control_fps": 30},
        state=lambda: {"step": 8 + len(steps), "step_limit": limit} if not host else {},
        cameras=lambda: views,
        camera_sources={"head": "workspace"},
        wait=steps.append,
        verdict=lambda: {
            "success": None if host else bool(steps) and mode in ("sim", "strict"),
            "metrics": {"private_xyz": 1},
        },
    )
    monkeypatch.setattr(cli, "_backend", lambda args: nullcontext(backend))
    requests = []

    def respond(self, body, timeout):
        request = json.loads(body)
        requests.append(request)
        if mode == "strict" and "chat_template_kwargs" in request:
            return 400, {"error": {"message": "Unknown field chat_template_kwargs"}}, None
        if len(requests) == 1:
            name, arguments = (
                "python",
                {
                    "code": (
                        "assert not hasattr(robot, 'move_arms')\n"
                        "assert not hasattr(robot, 'run_policy')\n"
                        "assert not hasattr(robot, 'estimate_3d')\n"
                        "print(robot.task)\n"
                        "robot.look('head',grid=True)"
                    )
                },
            )
        elif host:
            name, arguments = "finish", {"status": "done", "summary": "observed"}
        else:
            name, arguments = "python", {"code": "robot.wait(1)"}
        function = {"name": name, "arguments": json.dumps(arguments)}
        message = {"tool_calls": [{"type": "function", "function": function}]}
        finish = "length" if mode == "truncated" else "tool_calls"
        return 200, {"choices": [{"message": message, "finish_reason": finish}]}, None

    monkeypatch.setattr(_Gateway, "_post", respond)
    args = [
        "run",
        "--model",
        "demo",
        "--api-base",
        "http://127.0.0.1:1/v1",
        "--task",
        "example",
        "--max-turns",
        "2",
        "--output-dir",
        str(tmp_path),
    ]
    if host:
        args.extend(["--backend", "host", "--host", "fake", "--robot_model", "alohamini2pro"])
    if mode == "strict":
        args.append("--no-chat-template-kwargs")
    if mode == "truncated":
        with pytest.raises(RuntimeError, match="Incomplete Fast-RUA"):
            cli.main(args, in_simulator=True)
    else:
        assert cli.main(args, in_simulator=True) == (2 if mode == "step_limit" else 0)
    (directory,) = tmp_path.iterdir()
    result = json.loads((directory / "result.json").read_text())
    if mode == "truncated":
        assert result["success"] is None and not result["infrastructure_valid"]
        assert not (directory / "cells.jsonl").exists()
        return
    assert len(requests) == 2
    first, second = requests
    assert first["messages"][0]["content"] == system_prompt(PROMPT_DIR, "host" if host else None)
    assert "private_xyz" not in json.dumps(second)
    assert (first["temperature"], first["top_p"]) == ((0.35, 0.9) if host else (1.0, 0.95))
    assert first["max_tokens"] == 8192
    events = (json.loads(row) for row in (directory / "events.jsonl").read_text().splitlines())
    start = next(event for event in events if event["kind"] == "start")
    assert start["settings"]["sent"] == result["settings"]["sent"]
    for payload in (first, second, start["settings"]["sent"]):
        if mode == "strict":
            assert "chat_template_kwargs" not in payload
        else:
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert start["settings"]["sent"]["temperature"] == first["temperature"]
    assert second["messages"][-1]["content"][-1]["type"] == "image_url"
    assert second["messages"][-2]["role"] == "tool"
    assert result["infrastructure_valid"] and result["harness_revision"]
    assert result["segmentation"] == "none" and result["prompt_sha256"]
    assert not any(
        json.loads(r)["error"] for r in (directory / "cells.jsonl").read_text().splitlines()
    )
    if host:
        assert result["success"] is None and not steps
        assert result["finish"]["status"] == "done"
        assert "done" in first["tools"][1]["function"]["parameters"]["properties"]["status"]["enum"]
        assert "done" not in TOOLS[1]["function"]["parameters"]["properties"]["status"]["enum"]
        return
    assert first["tools"] == TOOLS and steps == [1]
    assert (result["step"], result["step_limit"]) == (9, limit)
    records = [json.loads(r) for r in (directory / "cells.jsonl").read_text().splitlines()]
    assert [(r["step_before"], r["step_after"]) for r in records] == [(8, 8), (8, 9)]
    assert not (directory / "frames/cell001_head.jpg").exists()
    assert (directory / "frames/cell002_head.jpg").is_file()
    if mode == "step_limit":
        assert result["end"] == "step_limit" and result["success"] is False
        return
    assert result["end"] == "success" and result["success"]
    monkeypatch.syspath_prepend(str(source_root()))
    from sft.scripts.export_episodes_to_sft import ImageStore, export_episode

    _, rows = export_episode(
        directory,
        0,
        ImageStore(tmp_path / "sft"),
        include_failed=False,
        keep_action_errors=False,
        images_max=20,
        images_low=14,
        stats=Counter(),
    )
    assert [len(row["images"]) for row in rows] == [1, 2]


def test_harness_rejects_unprotected_worker():
    pytest.importorskip("rua_harness")
    from alohamini.agents.fast_rua.episode import check_sandbox

    for note in (
        "landlock: unavailable; seccomp: 48 instructions (ok)",
        "landlock ABI 8: files limited; seccomp: skipped on platform",
    ):
        with pytest.raises(RuntimeError, match="Landlock"):
            check_sandbox(note)
