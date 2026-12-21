"""Fast-RUA GRPO environment. Each simulator process owns one physical episode."""

import io
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from fast_rua.envs.rua_harness.protocol import check_action
from fast_rua.sim.env import EpisodeLost, StatefulEnv

import alohamini
from alohamini.agents.fast_rua import SIM_CAMERAS, load_harness


class EmbodiChainEnv(StatefulEnv):
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {"embodichain": 1}}
    START_TIMEOUT_S = 600.0
    OPEN_TIMEOUT_S = 900.0
    STEP_TIMEOUT_S = 180.0
    SCHEMA = {}
    CAMERAS = SIM_CAMERAS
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
        # The simulator interpreter may not have the platform installed.
        platform_root = Path(alohamini.__file__).resolve().parent.parent
        env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(platform_root)])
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

    def open(self):
        # The Ray driver can import this class without loading the simulator or its GPU libraries.
        from alohamini_embodichain import TASKS
        from alohamini_embodichain.agent import Backend

        revision = load_harness(Path(os.environ["RUA_HARNESS_ROOT"]).parent)

        from alohamini.agents.fast_rua.adapter import AlohaMiniSession
        from alohamini.agents.fast_rua.episode import RobotEpisode, RobotSettings

        self.limit = int(os.environ["RUA_HARNESS_RL_MAX_TURNS"])
        self.budget = float(os.environ["RUA_HARNESS_RL_BUDGET_S"])
        assets = os.environ.get("ALOHAMINI_RUA_ASSETS")
        root = Path(os.environ["RUA_HARNESS_RECORDS"])
        with ExitStack() as stack:
            self.backend = stack.enter_context(
                Backend(
                    self.task,
                    self.seed,
                    asset_dir=Path(assets) if assets else None,
                    cameras=self.CAMERAS,
                )
            )
            self.instruction = getattr(self.backend, "instruction", TASKS[self.task])
            self.record = dict(
                bench="embodichain",
                task=self.task,
                seed=self.seed,
                instruction=self.instruction,
                agent="fast_rua",
                mode="grpo",
                harness_revision=revision,
                infrastructure_valid=False,
                success=None,
                cells=0,
                turns=0,
                end="interrupted",
            )
            self.session = AlohaMiniSession(self.backend, self.record)
            settings = RobotSettings(
                model="grpo",
                max_turns=self.limit,
                budget_s=self.budget,
                sam3_url=os.getenv("RUA_HARNESS_SAM3_URL", ""),
                depth=True,
            )
            self.episode = RobotEpisode(self.session, settings, root)
            stack.callback(self.episode.close_rollout)
            stack.callback(self.episode.rec.write_json, "result.json", self.record)
            text, pictures = self.episode.open_rollout()
            self.prompt = self.episode.conv.messages[0]["content"]
            self.steps = self.initial_step = self.session.step
            self.deadline = time.monotonic() + self.budget
            result = self._result("opened", text, pictures)
            result.update(
                native_tools=self.session.tools(),
                nudge_text=self.session.nudge_text(),
                nudges=settings.nudges,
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
        if reply > self.limit:
            return self._result("turn_limit", "", [])
        self.turns = self.record["turns"] = reply
        if time.monotonic() >= self.deadline:
            return self._result("time_limit", "", [])
        args = action["arguments"]
        if action["name"] == "finish":
            self.record["finish"] = args
            return self._result("finish", "", [])
        text, pictures = self.episode.rollout_cell(reply, args["code"])
        self.record["cells"] = self.episode.cells
        outcome = "cell"
        if self.session.out_of_steps:
            outcome = "step_limit"
        elif not self.session.remaining:
            outcome = "tool_limit"
        elif time.monotonic() >= self.deadline:
            outcome = "time_limit"
        return self._result(outcome, text, pictures)

    def _result(self, outcome, text, pictures):
        from PIL import Image

        verdict = self.session.verdict
        success = verdict["success"]
        if success:
            outcome = "success"
        self.terminal = outcome not in ("opened", "cell")
        if self.terminal:
            self.record.update(verdict, end=outcome, infrastructure_valid=True)
        before = self.steps - self.initial_step
        self.steps = self.session.step
        after = self.steps - self.initial_step
        actions = [{"control_step": i} for i in range(before + 1, after + 1)]
        images, content = [], []
        if not self.terminal:
            content.append({"type": "text", "text": text})
            for pic in pictures:
                with Image.open(io.BytesIO(pic.data)) as jpeg:
                    image = jpeg.convert("RGB")
                images.append(image)
                caption = f"[picture {pic.number}: {pic.caption}]"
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
            record_dir=str(self.episode.rec.dir),
        )

    def close(self):
        self.terminal = True
        self.resources.close()
