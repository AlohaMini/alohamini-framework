"""AlohaMini robot session for the unmodified Fast-RUA episode and worker."""

from copy import deepcopy
from uuid import uuid4

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.robot.host import describe_verdict
from rua_harness.robot.proxy import NotExecuted, RobotError
from rua_harness.robot.results import NotFound
from rua_harness.runtime.session import Session

from alohamini.agents import cells
from alohamini.agents.session import Observations
from alohamini.agents.tools import RobotTools
from alohamini.agents.types import ControlStepLimit

from .card import PROMPT_DIR, build_card
from .motion import Motion
from .scene import Scene

_MOTIONS = {"goto", "gripper", "home", "wait"}
_READS = {"state", "task"}
_VISION = {"camera", "image", "look", "find", "measure", "things", "to_world", "to_pixel"}


class AlohaMiniSession(Session):
    """Keep one observation per simulated step. Host views refresh on demand or after motion."""

    proxy = "rua_harness.benches.robotwin.proxy"
    step_limit = None

    def __init__(self, backend, metadata, *, max_calls=200):
        super().__init__({"task_name": metadata["task"], "eval_seed": metadata["seed"]})
        self.backend = backend
        self.metadata = metadata
        self.bench = metadata["bench"]
        self.real = self.bench == "host"
        self.remaining = max_calls
        self.scene = self.failure = self._step = None
        self._verdict = {}

    def record_name(self):
        return f"{self.bench}-{uuid4().hex[:12]}"

    def prompt_folder(self):
        return PROMPT_DIR

    def prompt_variant(self):
        return "host" if self.real else None

    @property
    def instruction(self):
        return self.metadata["instruction"]

    def open(self, settings, rec, attach):
        self.rec = rec
        if not self.real and hasattr(self.backend, "enable_step_budget"):
            self.backend.enable_step_budget()
        self.robot = RobotTools(
            self.backend, None, self.instruction, observe=Observations(rec).observe
        )
        self.robot.refresh()
        self.motion = Motion(self.robot)
        self._record_state(self.backend.state())
        self.scene = Scene(
            self.robot,
            self.motion,
            attach,
            sam3_url=settings.sam3_url,
            log=rec.event,
            step=self.step or 0,
        )
        settings.depth = any(view.depth is not None for view in self.robot.views.values())
        self.perception = self.scene.perception
        self.metadata.update(
            segmentation="sam3" if self.perception else "none",
            robot_mask=self.scene.robot_mask_available,
            cameras=getattr(self.backend, "camera_sources", self.metadata.get("cameras")),
            action_contract=dict(
                self.backend.action_contract(),
                model_frame="x_right_y_forward_z_up",
                model_point="tcp" if self.motion.point == "TCP" else "pad_midpoint",
            ),
        )

    def _record_state(self, state):
        self._step = state.get("step")
        self.step_limit = state.get("step_limit")
        self.rec.state({"state": state, "step": self.step})
        self._verdict = dict(self.backend.verdict(), step=self.step, step_limit=self.step_limit)

    def card(self, settings):
        return build_card(self.robot, self.motion, host=self.real, sam3_url=settings.sam3_url)

    def start_pictures(self):
        return list(self.frames().items())

    def frames(self):
        return {name: view.rgb for name, view in self.robot.views.items()}

    def tools(self):
        if not self.real:
            return super().tools()
        tools = deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["parameters"]["properties"]["status"]["enum"].append("done")
        finish["description"] = (
            "End the session and report observed results; no automatic physical success judge."
        )
        return tools

    def timing_note(self):
        if self.real:
            return "the real scene may change while you think."
        return super().timing_note()

    def nudge_text(self):
        if self.real:
            return "Use python to continue or finish to report what you observed."
        return super().nudge_text()

    def finished_text(self):
        return "Session ended for operator review." if self.real else super().finished_text()

    @property
    def step(self):
        return self._step

    @property
    def out_of_steps(self):
        return (
            self.step_limit is not None and self.step is not None and self.step >= self.step_limit
        )

    @property
    def over(self):
        return (
            self.failure is not None
            or self.remaining <= 0
            or self.out_of_steps
            or self.verdict.get("success") is True
        )

    def over_text(self):
        if self.failure:
            return "The robot session stopped."
        if self.verdict.get("success") is True or self.out_of_steps:
            return f"The episode is over: {describe_verdict(self.verdict)}."
        return "The robot call budget is exhausted."

    def dispatch(self, name, args, kwargs):
        if self.over:
            raise Stop(self.over_text())
        self.remaining -= 1
        try:
            return self._call(name, args, kwargs)
        except ControlStepLimit as exc:
            raise Stop(self.over_text()) from exc
        except (RobotError, NotFound, cells.RobotError, cells.NotFound) as exc:
            raise CallFailed(type(exc).__name__, str(exc)) from exc
        except PermissionError as exc:
            raise CallFailed("RobotError", str(exc)) from exc
        except (TypeError, ValueError) as exc:
            kind = "TypeError" if isinstance(exc, TypeError) else "ValueError"
            raise CallFailed(kind, str(exc)) from exc
        except CallFailed:
            raise
        except Exception as exc:
            # A broken control or perception link must not become a retryable cell error.
            self.failure = f"{type(exc).__name__}: {exc}"
            self.errors.append(self.failure)
            raise Stop(self.over_text()) from exc

    def _call(self, name, args, kwargs):
        if name in _VISION:
            # Project clicks and draw outlines on the frame the operator actually saw.
            if self.real and (name == "image" or (name == "look" and kwargs.get("masks") is None)):
                self.scene.capture(self.step or 0)
            return self.scene.dispatch(name, args, kwargs)
        if name in _READS:
            return self.motion.dispatch(name, args, kwargs)
        if name not in _MOTIONS:
            raise ValueError(f"Unknown robot tool {name!r}")
        try:
            result = self.motion.dispatch(name, args, kwargs)
        except (NotExecuted, cells.NotExecuted, PermissionError):
            raise
        except Exception as exc:
            # Host has no tick counter. Only plain argument errors leave its frame valid.
            # Blocked and Dropped derive from RobotError and need fresh feedback.
            if not self.real or type(exc) not in (
                TypeError,
                ValueError,
                RobotError,
                cells.RobotError,
            ):
                self._after_motion()
            raise
        if not getattr(result, "dry_run", False):
            self._after_motion()
        if self.step is not None and self.step_limit is not None:
            result.steps_left = max(0, self.step_limit - self.step)
        return result

    def _after_motion(self):
        state = self.backend.state()
        if self.step is not None and state.get("step") == self.step:
            return
        self._record_state(state)
        self.robot.refresh()
        self.scene.after_motion(self.step or 0)

    @property
    def verdict(self):
        return self._verdict

    def conclude(self, timeout_s):
        return self.verdict

    def report(self, finish):
        return {**self.metadata, **self.verdict, "success": self.verdict.get("success")}

    def close(self):
        if self.scene is not None:
            self.scene.close()
