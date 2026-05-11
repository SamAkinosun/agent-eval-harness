"""Agent interface and implementations.

Agents implement a single method:

    def complete(self, prompt: str, tools: list) -> AgentResponse

The MockAgent returns scripted responses keyed on prompt prefix or task id.
The AnthropicAgent calls the real Messages API.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]


@dataclass
class AgentResponse:
    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class Agent(Protocol):
    def complete(self, prompt: str, tools: List[Dict[str, str]] = None) -> AgentResponse: ...


class MockAgent:
    """Returns scripted responses. Useful in tests and demos.

    Pass a `script` dict mapping a key to an AgentResponse. The key is
    matched by exact prompt match first, then by `task_id` if you also
    pass `key_lookup` (e.g. set to a function that pulls the id from the
    prompt prefix).
    """

    def __init__(
        self,
        script: Dict[str, AgentResponse] = None,
        default: Optional[AgentResponse] = None,
        key_fn: Optional[Callable[[str], str]] = None,
    ):
        self.script = dict(script or {})
        self.default = default
        self.key_fn = key_fn
        self.calls: List[Dict[str, Any]] = []

    def complete(self, prompt: str, tools: List[Dict[str, str]] = None) -> AgentResponse:
        self.calls.append({"prompt": prompt, "tools": tools or []})
        # Exact prompt match first.
        if prompt in self.script:
            return self.script[prompt]
        if self.key_fn is not None:
            key = self.key_fn(prompt)
            if key in self.script:
                return self.script[key]
        if self.default is not None:
            return self.default
        return AgentResponse(text="(mock has no scripted response)", input_tokens=10, output_tokens=10)


class AnthropicAgent:
    """Minimal Anthropic Messages API agent. Stdlib only.

    Pass `api_key` directly; do not read it from env in this class.
    """

    BASE_URL = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6", max_tokens: int = 1024, timeout: float = 60.0):
        if not api_key or not isinstance(api_key, str):
            raise ValueError("api_key is required")
        self._api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self._timeout = timeout

    def complete(self, prompt: str, tools: List[Dict[str, str]] = None) -> AgentResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("input_schema", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.BASE_URL,
            data=body,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": self.API_VERSION,
                "content-type": "application/json",
            },
            method="POST",
        )
        start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace") if e.fp else ""
            raise RuntimeError(f"Anthropic API error {e.code}: {detail[:300]}") from e
        elapsed_ms = (time.time() - start) * 1000.0
        data = json.loads(raw)
        text_parts = []
        tool_calls: List[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(ToolCall(name=block.get("name", ""), args=block.get("input", {}) or {}))
        usage = data.get("usage", {})
        return AgentResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            latency_ms=elapsed_ms,
        )
