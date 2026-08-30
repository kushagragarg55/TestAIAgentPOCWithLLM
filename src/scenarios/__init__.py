"""Scenario domain model + loader.

`Scenario` has two concrete shapes that let single-turn and multi-turn
evaluation coexist:
  - `SingleTurnScenario` — the existing `data/scenarios.json` format.
  - `ConversationalScenario` — a scenario/outcome/persona golden (used in PR2).

`ScenarioLoader` auto-detects the shape per record, so the existing dataset
loads unchanged.
"""

from .models import (
    ConversationalScenario,
    Persona,
    Scenario,
    ScenarioKind,
    SingleTurnScenario,
)
from .loader import ScenarioLoader

__all__ = [
    "Scenario",
    "ScenarioKind",
    "SingleTurnScenario",
    "ConversationalScenario",
    "Persona",
    "ScenarioLoader",
]
