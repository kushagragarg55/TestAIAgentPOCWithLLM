"""Groq-backed `LLMProvider`.

Speaks Groq's OpenAI-compatible chat-completions API. Supports tool calling and
JSON mode, and carries an optional sliding-window rate limiter (preserved from
the original `GroqJudge`) for staying under Groq free-tier caps when Groq is
used as the judge.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional

from groq import Groq

from ..provider import LLMMessage, LLMProvider, LLMResponse, ToolCall, ToolSpec


class _SlidingWindowRateLimiter:
    """Paces calls to stay under a request-count and token-count budget per window."""

    def __init__(self, max_requests: int, max_tokens: int, window_seconds: float = 60.0):
        self._max_requests = max_requests
        self._max_tokens = max_tokens
        self._window = window_seconds
        self._events: deque = deque()  # (timestamp, tokens)

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] > self._window:
            self._events.popleft()

    def wait_for_slot(self, estimated_tokens: int) -> None:
        while True:
            now = time.monotonic()
            self._prune(now)
            request_count = len(self._events)
            token_count = sum(tokens for _, tokens in self._events)
            if request_count < self._max_requests and token_count + estimated_tokens <= self._max_tokens:
                return
            sleep_for = self._window - (now - self._events[0][0]) + 0.1
            time.sleep(max(sleep_for, 0.1))

    def record(self, tokens: int) -> None:
        self._events.append((time.monotonic(), tokens))


def _to_groq_message(message: LLMMessage) -> Dict[str, Any]:
    """Translate an `LLMMessage` into a Groq/OpenAI chat message dict."""
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content or "",
        }
    payload: Dict[str, Any] = {"role": message.role, "content": message.content or ""}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in message.tool_calls
        ]
    return payload


class GroqProvider(LLMProvider):
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        api_key_env: str = "GROQ_API_KEY",
        timeout_s: float = 30.0,
        max_retries: int = 2,
        rate_limit: Optional[Dict[str, Any]] = None,
        **default_params: Any,
    ) -> None:
        super().__init__(model_name, **default_params)
        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"Groq API key not found (looked in ${api_key_env}). "
                "Copy .env.example to .env and set your key."
            )
        self._client = Groq(api_key=key, timeout=timeout_s, max_retries=max_retries)
        self._limiter: Optional[_SlidingWindowRateLimiter] = None
        self._max_completion_tokens = int((rate_limit or {}).get("max_completion_tokens", 512))
        if rate_limit:
            self._limiter = _SlidingWindowRateLimiter(
                max_requests=int(rate_limit.get("max_requests_per_minute", 30)),
                max_tokens=int(rate_limit.get("max_tokens_per_minute", 12_000)),
            )

    @classmethod
    def from_config(cls, config: "ProviderConfig") -> "GroqProvider":  # noqa: F821
        params = dict(config.params)
        return cls(
            model_name=config.model,
            api_key_env=config.api_key_env or "GROQ_API_KEY",
            timeout_s=config.timeout_s,
            rate_limit=params.pop("rate_limit", None),
            **params,
        )

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[ToolSpec]] = None,
        json_mode: bool = False,
        **overrides: Any,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {"model": self.model_name, "temperature": 0.0}
        kwargs.update(self.default_params)
        kwargs.update(overrides)
        kwargs["messages"] = [_to_groq_message(m) for m in messages]
        if tools:
            kwargs["tools"] = [t.to_openai() for t in tools]
            kwargs.setdefault("tool_choice", "auto")
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        prompt_chars = sum(len(m.content or "") for m in messages)
        estimated_tokens = prompt_chars // 4 + self._max_completion_tokens
        if self._limiter is not None:
            self._limiter.wait_for_slot(estimated_tokens)

        response = self._client.chat.completions.create(**kwargs)

        if self._limiter is not None:
            actual = getattr(getattr(response, "usage", None), "total_tokens", None) or estimated_tokens
            self._limiter.record(actual)

        msg = response.choices[0].message
        tool_calls: List[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        return LLMResponse(
            content=msg.content or "",
            tool_calls=tool_calls,
            finish_reason=response.choices[0].finish_reason,
            raw=response,
        )
