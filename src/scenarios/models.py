"""Scenario value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ScenarioKind(str, Enum):
    SINGLE_TURN = "single_turn"
    CONVERSATIONAL = "conversational"


@dataclass
class Scenario:
    """Base scenario. Subclasses declare their `kind`."""

    id: int
    description: str = ""

    @property
    def kind(self) -> ScenarioKind:  # pragma: no cover - overridden
        raise NotImplementedError


@dataclass
class SingleTurnScenario(Scenario):
    """One user message with an expected answer and expected tool calls."""

    user_input: str = ""
    expected_output: str = ""
    expected_tools: List[str] = field(default_factory=list)

    @property
    def kind(self) -> ScenarioKind:
        return ScenarioKind.SINGLE_TURN


@dataclass
class Persona:
    characteristics: str = ""


@dataclass
class ConversationalScenario(Scenario):
    """A multi-turn golden: what the conversation is about + what success is.

    Used by PR2's `MultiTurnStrategy` / DeepEval `ConversationSimulator`.
    """

    scenario: str = ""
    expected_outcome: str = ""
    persona: Optional[Persona] = None
    max_turns: int = 10

    @property
    def kind(self) -> ScenarioKind:
        return ScenarioKind.CONVERSATIONAL
