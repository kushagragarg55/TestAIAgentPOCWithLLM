"""Load scenarios from JSON, auto-detecting single-turn vs conversational.

Detection is by shape, so the existing `data/scenarios.json` (records with
`user_input`) loads as `SingleTurnScenario` with no migration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .models import (
    ConversationalScenario,
    Persona,
    Scenario,
    ScenarioKind,
    SingleTurnScenario,
)


class ScenarioLoader:
    @staticmethod
    def detect_kind(record: Dict[str, Any]) -> ScenarioKind:
        if "user_input" in record:
            return ScenarioKind.SINGLE_TURN
        if "scenario" in record or "expected_outcome" in record:
            return ScenarioKind.CONVERSATIONAL
        raise ValueError(
            f"Cannot determine scenario kind for record: {record!r}. "
            "Expected 'user_input' (single-turn) or 'scenario' (conversational)."
        )

    @classmethod
    def _build(cls, record: Dict[str, Any]) -> Scenario:
        kind = cls.detect_kind(record)
        if kind is ScenarioKind.SINGLE_TURN:
            return SingleTurnScenario(
                id=record["id"],
                description=record.get("description", ""),
                user_input=record["user_input"],
                expected_output=record.get("expected_output", ""),
                expected_tools=list(record.get("expected_tools", [])),
            )
        persona = record.get("persona")
        return ConversationalScenario(
            id=record["id"],
            description=record.get("description", ""),
            scenario=record.get("scenario", ""),
            expected_outcome=record.get("expected_outcome", ""),
            persona=Persona(**persona) if isinstance(persona, dict) else None,
            max_turns=int(record.get("max_turns", 10)),
        )

    @classmethod
    def load(cls, path: Path) -> List[Scenario]:
        records = json.loads(Path(path).read_text())
        return [cls._build(r) for r in records]
