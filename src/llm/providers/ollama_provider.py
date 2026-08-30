"""Ollama-backed `LLMProvider` for a locally-running model.

Used as the default judge (`qwen2:7b`) so grading has no rate limits and needs
no API key. Talks to Ollama's `/api/chat` endpoint. Tool calling is not wired
in this layer yet — the judge and simulator roles don't need it — so passing
`tools` raises rather than silently dropping them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from ..provider import LLMMessage, LLMProvider, LLMResponse, ToolSpec

DEFAULT_HOST = "http://localhost:11434"


def _to_ollama_message(message: LLMMessage) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"role": message.role, "content": message.content or ""}
    if message.tool_call_id:
        # Ollama uses the same 'tool' role; it ignores unknown keys.
        payload["tool_call_id"] = message.tool_call_id
    return payload


class OllamaProvider(LLMProvider):
    def __init__(
        self,
        model_name: str,
        host: str = DEFAULT_HOST,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        **default_params: Any,
    ) -> None:
        super().__init__(model_name, **default_params)
        self._host = host.rstrip("/")
        self._timeout_s = timeout_s
        self._temperature = temperature

    @classmethod
    def from_config(cls, config: "ProviderConfig") -> "OllamaProvider":  # noqa: F821
        params = dict(config.params)
        return cls(
            model_name=config.model,
            host=params.pop("host", DEFAULT_HOST),
            timeout_s=config.timeout_s if config.timeout_s else 120.0,
            **params,
        )

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[ToolSpec]] = None,
        json_mode: bool = False,
        **overrides: Any,
    ) -> LLMResponse:
        if tools:
            raise NotImplementedError(
                "OllamaProvider does not wire tool calling yet; use a provider "
                "that supports tools (e.g. GroqProvider) for the agent-under-test."
            )

        options: Dict[str, Any] = {"temperature": self._temperature}
        options.update({k: v for k, v in overrides.items() if k not in ("model", "messages")})
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [_to_ollama_message(m) for m in messages],
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"

        response = requests.post(f"{self._host}/api/chat", json=payload, timeout=self._timeout_s)
        response.raise_for_status()
        body = response.json()
        return LLMResponse(content=body["message"]["content"], raw=body)
