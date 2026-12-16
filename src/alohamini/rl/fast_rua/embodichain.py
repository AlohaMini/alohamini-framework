"""Fast-RUA GRPO environment. Each simulator process owns one physical episode."""

import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from fast_rua.envs.rua_harness.protocol import check_action
from fast_rua.sim.env import EpisodeLost, StatefulEnv


class EmbodiChainEnv(StatefulEnv):
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {"embodichain": 1}}
    START_TIMEOUT_S = 600.0
    OPEN_TIMEOUT_S = 900.0
    STEP_TIMEOUT_S = 180.0
    SCHEMA = {}
    CAMERAS = ("head",)
    ENVIRONMENT_PROMPT = ""
    LOG_KEYS = ("native_steps", "record_dir")

    @classmethod
    def server_n(cls, config, cluster_resources):
        count = int(config["server_n"])
        available = int(cluster_resources.get("embodichain", 0))
        if not 1 <= count <= available:
            raise ValueError(f"Requested {count} EmbodiChain servers, Ray offers {available}")
        return count

    @classmethod
    def session_cap(cls, config):
        return int(config["server_n"])

    @classmethod
    def task_name(cls, env_args):
        return env_args["task"]

    @classmethod
    def setup_env(cls, context):
        from fast_rua.sim.process import SimulatorProcess

        config = context.config
        if not config.get("native_xml"):
            raise ValueError("EmbodiChain requires the Fast-RUA native tool protocol")
        root = Path(config["harness_root"]).expanduser().resolve()
        if not (root / "src/rua_harness/kernel/worker.py").is_file():
            raise FileNotFoundError(f"Fast-RUA harness unavailable at {root}")
        python = Path(config["sim_python"]).expanduser().absolute()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise FileNotFoundError(f"EmbodiChain interpreter unavailable at {python}")
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env.pop("VIRTUAL_ENV", None)
        env["PATH"] = os.pathsep.join([str(python.parent), *os.get_exec_path(env)])
        env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(Path(__file__).parents[3])])
        gpu = config.get("sim_gpu") or env.get("ALOHAMINI_EMBODICHAIN_GPU")
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if env.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            raise ValueError(
                "EmbodiChain RGB-D rendering needs --sim-gpu or ALOHAMINI_EMBODICHAIN_GPU"
            )
        env.update(
            RUA_HARNESS_ROOT=str(root),
            RUA_HARNESS_RECORDS=str(context.log_dir.resolve() / "episodes"),
            RUA_HARNESS_SAM3_URL=config.get("sam3_url") or "",
            RUA_HARNESS_RL_MAX_TURNS=str(config["max_turns"]),
            RUA_HARNESS_RL_BUDGET_S=str(config["budget_s"]),
            ALOHAMINI_RUA_ASSETS=str(config.get("asset_dir") or ""),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        process = SimulatorProcess("embodichain", cls, str(python), [], env, root, context.log_dir)
        return [process], 1

    def __init__(self, task: str, seed: int):
        self.task = task
        self.seed = seed
        self.resources = ExitStack()
        self.terminal = False
        self.turns = 0
        self.calls = 0

    def open(self):
        # The Ray driver can import this class without loading the simulator or its GPU libraries.
        from alohamini_embodichain import TASKS
        from alohamini_embodichain.agent import Backend
        from rua_harness.runtime.episode import NUDGE, TOOLS, Settings

        from alohamini.agents.cells import Cells
        from alohamini.agents.fast_rua.adapter import prompt
        from alohamini.agents.session import record_episode
        from alohamini.agents.tools import RobotTools
        from alohamini.agents.vision import Vision

        self.limit = int(os.environ["RUA_HARNESS_RL_MAX_TURNS"])
        self.budget = float(os.environ["RUA_HARNESS_RL_BUDGET_S"])
        assets = os.environ.get("ALOHAMINI_RUA_ASSETS")
        harness = Path(os.environ["RUA_HARNESS_ROOT"]) / "src"
        root = Path(os.environ["RUA_HARNESS_RECORDS"])
        self.instruction = TASKS[self.task]
        metadata = dict(
            bench="embodichain",
            task=self.task,
            seed=self.seed,
            instruction=self.instruction,
            agent="fast_rua",
            mode="grpo",
            cells=0,
            errors=0,
            turns=0,
            end="closed",
        )
        with ExitStack() as stack:
            self.session, self.record = stack.enter_context(record_episode(root, metadata))
            self.backend = stack.enter_context(
                Backend(self.task, self.seed, asset_dir=Path(assets) if assets else None)
            )
            self.record.update(action_contract=self.backend.action_contract())
            self.instruction = self.record["instruction"] = getattr(
                self.backend, "instruction", self.instruction
            )
            vision = Vision(os.environ.get("RUA_HARNESS_SAM3_URL"))
            stack.callback(vision.close)
            self.tools = RobotTools(
                self.backend, vision, self.instruction, observe=self.session.observe
            )
            self.cells = stack.enter_context(Cells(harness, self.tools.dispatch))
            self.tools.refresh()
            self.prompt = prompt(self.tools)
            state = self.backend.state()
            self.session.start(self.prompt, self.instruction, self.tools.views, state)
            self.steps = self.initial_step = state["step"]
            self.deadline = time.monotonic() + self.budget
            result = self._result("opened", self.instruction, state)
            result.update(
                native_tools=TOOLS,
                nudge_text=NUDGE,
                nudges=Settings.nudges,
                reply_limit=self.limit,
                seconds_remaining=self.budget,
            )
            self.resources = stack.pop_all()
            return result

    def step(self, action):
        if self.terminal or not hasattr(self, "deadline"):
            raise RuntimeError("Episode is not active")
        # The native loop can send multiple sequential calls from the same model reply.
        reply = self.turns + 1
        if isinstance(action, dict) and "reply_number" in action:
            reply = action["reply_number"]
            if type(reply) is not int or reply < max(self.turns, 1):
                raise ValueError("Expected a nondecreasing model reply number")
            action = action["action"]
        check_action(action)
        try:
            return self._apply(reply, action)
        except (EOFError, OSError, RuntimeError) as exc:
            self.terminal = True
            self.resources.__exit__(*sys.exc_info())
            raise EpisodeLost("EmbodiChain simulator or Python worker stopped") from exc

    def _apply(self, reply, action):
        from alohamini.agents.runtime import Decision, run_cell

        if reply > self.limit:
            return self._result("turn_limit", "", self.backend.state())
        self.turns = self.record["turns"] = reply
        if time.monotonic() >= self.deadline:
            return self._result("time_limit", "", self.backend.state())
        self.calls += 1
        args = action["arguments"]
        if action["name"] == "finish":
            self.record["finish_status"] = args["status"]
            self.session.decision(
                self.calls, Decision(text=args["summary"], finish=True, status=args["status"])
            )
            return self._result("finish", "", self.backend.state())
        code = args["code"]
        self.session.decision(self.calls, Decision(code=code))
        output, error, state = run_cell(self.calls, code, self.tools, self.cells, self.session)
        self.record["cells"] += 1
        self.record["errors"] += int(bool(error))
        text = "\n".join(part for part in (output, error) if part)
        outcome = "cell"
        if not self.tools.remaining:
            outcome = "tool_limit"
        elif time.monotonic() >= self.deadline:
            outcome = "time_limit"
        return self._result(outcome, text, state)

    def _result(self, outcome, text, state):
        from PIL import Image

        verdict = self.backend.verdict()
        success = verdict["success"]
        if success:
            outcome = "success"
        self.terminal = outcome not in ("opened", "cell")
        if self.terminal:
            self.record.update(verdict, end=outcome)
        before = self.steps - self.initial_step
        self.steps = state["step"]
        after = self.steps - self.initial_step
        actions = [{"control_step": i} for i in range(before + 1, after + 1)]
        images, content = [], []
        if not self.terminal:
            text += f"\nState: {json.dumps(state, allow_nan=False)}"
            content.append({"type": "text", "text": text})
            pictures = self.tools.pictures or [
                (name, view.rgb, {}) for name, view in self.tools.views.items()
            ]
            for name, rgb, info in pictures:
                image = Image.fromarray(rgb)
                images.append(image)
                caption = f"{name} {json.dumps(info)}" if info else name
                content.append({"type": "text", "text": caption})
                content.append({"type": "image", "image": image})
        return dict(
            images=images or None,
            content=content or None,
            system_prompt=self.prompt,
            state=None,
            actions=actions,
            rewards=[float(success)] if self.terminal else [],
            done=self.terminal,
            executed=len(actions),
            native_steps=after,
            outcome=outcome,
            instruction=self.instruction,
            record_dir=str(self.session.records.dir),
        )

    def close(self):
        self.terminal = True
        self.resources.close()
