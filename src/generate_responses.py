"""Step 1: Run each scenario through the agent tiers using tool calling.

Thin entrypoint over the framework: the vendor and per-tier models come from
`eval.yaml` (agent block), the LLM calls go through `ProviderFactory`, and the
agentic loop lives in `SupportAgent`. Output format is unchanged — one row per
(scenario, tier) written to results/agent_traces.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from agent import SupportAgent, build_support_registry
from config import EvalConfig
from llm import ProviderFactory
from scenarios import ScenarioLoader

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = ROOT / "data" / "scenarios.json"
OUTPUT_PATH = ROOT / "results" / "agent_traces.json"


def main() -> None:
    config = EvalConfig.load()
    tier_configs = config.agent_tiers()
    scenarios = ScenarioLoader.load(SCENARIOS_PATH)
    tools = build_support_registry()

    # Build one agent per tier (one provider each) up front.
    agents = {
        tier: SupportAgent(ProviderFactory.create(provider_config), tools)
        for tier, provider_config in tier_configs.items()
    }

    traces = []
    for scenario in scenarios:
        for tier, agent in agents.items():
            model = tier_configs[tier].model
            print(f"[s{scenario.id}] {tier:<6} ({model}) ... ", end="", flush=True)
            turn = agent.respond(history=[], user_input=scenario.user_input)
            tool_calls = [
                {"name": tc.name, "args": tc.arguments, "output": output}
                for tc, output in zip(turn.tool_calls, turn.tool_outputs)
            ]
            tools_used = [tc["name"] for tc in tool_calls]
            print(f"tools={tools_used or 'none'}")
            traces.append({
                "id": scenario.id,
                "tier": tier,
                "model": model,
                "user_input": scenario.user_input,
                "expected_output": scenario.expected_output,
                "expected_tools": scenario.expected_tools,
                "tool_calls": tool_calls,
                "final_output": turn.content,
            })
            time.sleep(0.5)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(traces, indent=2))
    print(f"\nWrote {len(traces)} agent traces to {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
