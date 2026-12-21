"""OpenAI-compatible transport with one explicit function call per decision."""

import json
import os
import time


def _message(data):
    """Reject incomplete generations before dispatching any robot commands."""
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("choices"), list)
        or len(data["choices"]) != 1
    ):
        raise ValueError("Expected one completion from the agent gateway")
    choice = data["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("Missing agent gateway message")
    if choice.get("finish_reason") not in (None, "stop", "tool_calls"):
        raise ValueError("Agent gateway returned an incomplete generation")
    message = choice["message"]
    text = message.get("content")
    text = text if isinstance(text, str) else ""
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        return text, None, None
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("Expected one tool call per model decision")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise ValueError("Expected a function call")
    function = call.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise ValueError("Expected a named function")
    args = function.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Expected an object of tool arguments")
    return text, function["name"], args


class GatewayAgent:
    def __init__(self, api_base, model):
        import httpx

        key = os.environ.get("ALOHAMINI_AGENT_API_KEY") or "local"
        self.model = model
        self.gateway = httpx.Client(
            base_url=api_base.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            trust_env=False,
        )

    def close(self):
        self.gateway.close()

    def ask(self, session):
        import httpx

        body = {"model": self.model, "messages": session.wire(), "max_tokens": 8192}
        if self.tools:
            body.update(tools=self.tools, tool_choice="auto")
        deadline = time.monotonic() + 150
        for attempt in range(2):
            try:
                response = self.gateway.post(
                    "chat/completions", json=body, timeout=min(120, deadline - time.monotonic())
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in (408, 409, 425, 429) and status < 500:
                    raise RuntimeError(
                        f"Agent gateway refused the request (HTTP {status})"
                    ) from exc
                failure = f"HTTP {status}"
            except httpx.TransportError as exc:
                failure = type(exc).__name__
            else:
                return _message(response.json())
            if attempt or time.monotonic() + 2 >= deadline:
                raise RuntimeError(f"Agent gateway failed: {failure}")
            time.sleep(2)
