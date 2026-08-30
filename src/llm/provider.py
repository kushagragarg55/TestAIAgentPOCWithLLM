"""Core vendor-agnostic LLM interface and message/response value types.

These types are the *lingua franca* between callers (agents, judge adapter,
simulator) and concrete vendor providers. A caller never touches a vendor SDK
directly — it builds `LLMMessage`s, calls `LLMProvider.chat()`, and reads an
`LLMResponse`. Each provider is responsible for translating to/from its vendor's
wire format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolSpec:
    """A tool the model may call — vendor-neutral description."""

    name: str
    description: str
    parameters: Dict[str, Any]

    def to_openai(self) -> Dict[str, Any]:
        """Serialize to the OpenAI/Groq `tools=[...]` function schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None


@dataclass
class LLMMessage:
    """One message in a chat exchange.

    `role` is one of "system" | "user" | "assistant" | "tool". Assistant
    messages may carry `tool_calls`; tool-result messages carry `tool_call_id`.
    """

    role: str
    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None


@dataclass
class LLMResponse:
    """A provider's reply, normalized across vendors."""

    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: Optional[str] = None
    raw: Any = None


class LLMProvider(ABC):
    """Abstract chat LLM. Subclass once per vendor and register with the factory.

    Implementations must:
      - translate `LLMMessage`s to their vendor wire format and back,
      - honor `tools` (may raise `NotImplementedError` if the vendor/model has
        no tool support), and
      - honor `json_mode` by requesting structured/JSON output.
    """

    def __init__(self, model_name: str, **default_params: Any) -> None:
        self.model_name = model_name
        self.default_params: Dict[str, Any] = default_params

    @classmethod
    def from_config(cls, config: "ProviderConfig") -> "LLMProvider":  # noqa: F821
        """Build a provider from a `ProviderConfig`. Overridden per vendor when
        the vendor needs extra wiring (api keys, hosts, rate limits)."""
        return cls(model_name=config.model, **config.params)

    @abstractmethod
    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[ToolSpec]] = None,
        json_mode: bool = False,
        **overrides: Any,
    ) -> LLMResponse:
        """Send a chat request and return a normalized response."""
        raise NotImplementedError

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        """Single-prompt convenience used by the DeepEval judge adapter."""
        response = self.chat(
            [LLMMessage(role="user", content=prompt)],
            json_mode=json_mode,
        )
        return response.content

    async def a_generate(self, prompt: str, json_mode: bool = False) -> str:
        """Async variant. Defaults to the sync path; override for true async."""
        return self.generate(prompt, json_mode=json_mode)
