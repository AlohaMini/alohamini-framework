"""OpenAI-compatible transport with one complete tool call per turn."""

import json
import os
import time


class GatewayAgent:
    def __init__(self, api_base, model):
        from rua_harness.runtime.llm import Gateway

        self.gateway = Gateway(
            api_base,
            os.environ.get("ALOHAMINI_AGENT_API_KEY")
            or os.environ.get("FAST_RUA_API_KEY", "local"),
            model,
            reasoning_effort=None,
            stream=False,
            retries=1,
            request_timeout_s=120,
        )

    def close(self):
        self.gateway.close()

    def ask(self, session):
        from rua_harness.runtime.llm import GatewayError

        try:
            answer = self.gateway.ask(session.wire(), self.tools, deadline=time.monotonic() + 150)
        except GatewayError as exc:
            raise RuntimeError(f"Agent gateway failed: {exc}") from exc
        if not answer.calls:
            return answer.text, None, None
        if len(answer.calls) != 1:
            raise ValueError("Expected one tool call per model decision")
        function = answer.calls[0]["function"]
        args = function["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError("Expected an object of tool arguments")
        return answer.text, function["name"], args
