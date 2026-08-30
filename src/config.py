"""Configuration layer: load per-role provider settings from `eval.yaml`.

`ProviderConfig` is the vendor-neutral description the `ProviderFactory`
consumes. `EvalConfig` groups the three roles (agent / judge / simulator) and
resolves the agent's per-tier models into individual `ProviderConfig`s.

Secrets stay out of the YAML: `api_key_env` names an environment variable
(loaded from `.env`) rather than embedding a key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "eval.yaml"

# Reserved keys in a role block that are not free-form provider params.
_RESERVED = {"vendor", "model", "tiers", "api_key_env", "timeout_s"}


@dataclass
class ProviderConfig:
    """Everything `ProviderFactory.create()` needs to build one provider."""

    vendor: str
    model: str
    api_key_env: Optional[str] = None
    timeout_s: float = 30.0
    params: Dict[str, Any] = field(default_factory=dict)


def _build_provider_config(
    block: Dict[str, Any],
    defaults: Dict[str, Any],
    model: str,
) -> ProviderConfig:
    params = {k: v for k, v in defaults.items() if k not in ("timeout_s",)}
    params.update({k: v for k, v in block.items() if k not in _RESERVED})
    return ProviderConfig(
        vendor=block["vendor"],
        model=model,
        api_key_env=block.get("api_key_env"),
        timeout_s=float(block.get("timeout_s", defaults.get("timeout_s", 30.0))),
        params=params,
    )


@dataclass
class EvalConfig:
    agent_block: Dict[str, Any]
    judge_block: Dict[str, Any]
    simulator_block: Optional[Dict[str, Any]]
    defaults: Dict[str, Any]

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "EvalConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        if "agent" not in data or "judge" not in data:
            raise ValueError(f"{path} must define at least 'agent' and 'judge' blocks.")
        return cls(
            agent_block=data["agent"],
            judge_block=data["judge"],
            simulator_block=data.get("simulator"),
            defaults=data.get("defaults", {}),
        )

    def judge(self) -> ProviderConfig:
        return _build_provider_config(
            self.judge_block, self.defaults, self.judge_block["model"]
        )

    def simulator(self) -> Optional[ProviderConfig]:
        if not self.simulator_block:
            return None
        return _build_provider_config(
            self.simulator_block, self.defaults, self.simulator_block["model"]
        )

    def agent_tiers(self) -> Dict[str, ProviderConfig]:
        """Map each tier name to its own `ProviderConfig`.

        Supports either `tiers: {name: model}` (the benchmark) or a single
        `model:` (a one-off agent), which is returned under the tier "default".
        """
        tiers = self.agent_block.get("tiers")
        if tiers:
            return {
                tier: _build_provider_config(self.agent_block, self.defaults, model)
                for tier, model in tiers.items()
            }
        return {
            "default": _build_provider_config(
                self.agent_block, self.defaults, self.agent_block["model"]
            )
        }
