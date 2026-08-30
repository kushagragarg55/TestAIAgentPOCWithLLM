"""Agent interface and its turn output type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from llm import LLMMessage, ToolCall


@dataclass
class AgentTurn:
    """One assistant turn: final text plus any tools it called (with outputs).

    `tool_calls` and `tool_outputs` are parallel lists — `tool_outputs[i]` is the
    result of executing `tool_calls[i]`.
    """

    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_outputs: List[str] = field(default_factory=list)


class Agent(ABC):
    """A conversational agent under test."""

    @abstractmethod
    def respond(self, history: Optional[List[LLMMessage]], user_input: str) -> AgentTurn:
        """Produce the next assistant turn given prior `history` and a new message.

        `history` is a list of prior `LLMMessage`s (empty/None for single-turn).
        """
        raise NotImplementedError
