"""Use Fast-RUA's conversation, kernel and episode lifecycle on a platform backend."""

import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass

from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.llm import Gateway, GatewayError

from alohamini.datasets.experience.storage import atomic_json

from . import IMAGES_LOW, IMAGES_MAX
from .adapter import AlohaMiniSession


@dataclass
class RobotSettings(Settings):
    """Keep the same conversation window for inference and GRPO rollouts."""

    images_max: int = IMAGES_MAX
    images_low: int = IMAGES_LOW
    ladder: bool = False

    def api_key(self):
        # Never send an unrelated OpenAI credential to a user-specified endpoint.
        return os.getenv("ALOHAMINI_AGENT_API_KEY") or os.getenv("FAST_RUA_API_KEY") or "local"


class _Gateway(Gateway):
    def __init__(self, settings, options, log):
        super().__init__(
            settings.api_base,
            settings.api_key(),
            settings.model,
            max_tokens=settings.max_tokens,
            reasoning_effort=None,
            stream=False,
            log=log,
        )
        self.options = options

    def body(self, messages, tools):
        return {**super().body(messages, tools), **self.options}

    def settings(self):
        return {**super().settings(), **self.options}

    def ask(self, *args, **kwargs):
        reply = super().ask(*args, **kwargs)
        if reply.finish_reason not in (None, "stop", "tool_calls"):
            raise GatewayError("Incomplete Fast-RUA generation", "refused")
        return reply


def check_sandbox(note):
    """The upstream worker reports unsupported kernel isolation in its ready message."""
    if not (
        note.startswith("landlock ABI ") and "; seccomp: " in note and " instructions (" in note
    ):
        raise RuntimeError(f"Fast-RUA requires Landlock and seccomp: {note}")


class RobotEpisode(Episode):
    """RuaHarness owns the worker and transcript. GRPO supplies replies without a gateway."""

    transport = None

    def _setup(self):
        super()._setup()
        check_sandbox(self.kernel.sandbox_note)
        # Episode constructs its own HTTP client. No generation happens until _loop.
        self.gateway.close()
        self.gateway = self.transport
        self.session.metadata["prompt_sha256"] = hashlib.sha256(
            self.conv.messages[0]["content"].encode()
        ).hexdigest()

    def open_rollout(self):
        """GRPO provides each reply, using the same start card, worker and feedback."""
        self._setup()
        return self.conv.messages[1]["content"][0]["text"], list(self.conv.pictures.values())

    def rollout_cell(self, turn, code):
        self.turns = turn
        self.turn_pictures = []
        text = self._cell(code)
        if self.session.failure:
            raise RuntimeError(self.session.failure)
        self.session.pictures_shown()
        return text, self.turn_pictures

    def close_rollout(self):
        for resource in (self.kernel, self.gateway, self.session, self.rec):
            if resource is not None:
                resource.close()

    def _cell(self, code):
        check_sandbox(self.kernel.sandbox_note)
        if self.kernel.proc is None or self.kernel.proc.poll() is not None:
            raise RuntimeError("Fast-RUA worker exited")
        text = super()._cell(code)
        if self.session.step_limit is None and self.session.step is not None:
            # Keep the physical tick in records even on an unbounded backend.
            step = self.session.step
            text = text.replace(f"— step {step} of None · reply ", f"— step {step} · reply ")
        if self.kernel.proc is None or self.kernel.starts != 1:
            raise RuntimeError("Fast-RUA worker lost its session")
        return text

    def _settings_record(self):
        # The harness emits its start event before _setup can replace its HTTP client.
        record = super()._settings_record()
        if self.transport is not None:
            record["sent"] = self.transport.settings()
        else:
            record.pop("sent", None)  # GRPO provides the replies.
        return record


def run_episode(args, backend_factory, root, metadata):
    real = args.backend == "host"
    sampling = {
        "temperature": (0.35 if real else 1.0) if args.temperature is None else args.temperature,
        "top_p": (0.9 if real else 0.95) if args.top_p is None else args.top_p,
    }
    settings = RobotSettings(
        model=metadata["model"],
        api_base=args.api_base or "http://127.0.0.1/v1",
        reasoning_effort="",
        stream=False,
        max_turns=args.max_turns,
        sam3_url=args.sam3_url or "",
        depth=not real,
        budget_s=7200,
    )
    metadata.update(
        sampling=sampling,
        transport="transformers" if args.local_model else "gateway",
        infrastructure_valid=False,
    )
    with ExitStack() as display, ExitStack() as stack:
        gateway = None
        if args.local_model:
            from .local import LocalFastRua

            gateway = LocalFastRua(
                args.local_model,
                python=args.model_python,
                device=args.device,
                load_in_4bit=args.load_in_4bit,
                vision_on_cpu=args.vision_on_cpu,
                lora=args.lora,
                sampling=sampling,
                seed=args.seed,
            )
            stack.callback(gateway.close)
            metadata.update(load_in_4bit=args.load_in_4bit, vision_on_cpu=args.vision_on_cpu)
        backend = (display if args.viewer else stack).enter_context(backend_factory(args))
        if not args.instruction and not real:
            metadata["instruction"] = getattr(backend, "instruction", args.task)
        session = AlohaMiniSession(backend, metadata, max_calls=args.max_calls)
        episode = RobotEpisode(session, settings, root)
        if gateway is None:
            options = dict(sampling)
            if not args.no_chat_template_kwargs:
                options["chat_template_kwargs"] = {"enable_thinking": False}
            gateway = _Gateway(settings, options, episode.rec.event)
            stack.callback(gateway.close)
        episode.transport = gateway
        episode.run()
        path = episode.rec.dir / "result.json"
        result = json.loads(path.read_text())
        valid = episode.end in {
            "episode_over",
            "turn_limit",
            "finish",
            "time_limit",
            "no_tool_call",
        }
        valid = valid and not result["errors"] and (real or type(result["success"]) is bool)
        result["infrastructure_valid"] = valid
        if not valid or real:
            result["success"] = None
        if valid and result["success"] is True:
            result["end"] = "success"
        elif valid and session.out_of_steps:
            result["end"] = "step_limit"
        elif valid and session.remaining <= 0:
            result["end"] = "call_limit"
        atomic_json(path, result)
        print(json.dumps({"record": str(path.parent), **result}, ensure_ascii=False), flush=True)
        if not valid:
            raise RuntimeError(
                f"Fast-RUA episode failed: {result['errors'] or result['end']} ({path})"
            )
        if args.viewer:
            display.callback(backend.wait_for_viewer_close)
        return 2 if result["success"] is False else 0
