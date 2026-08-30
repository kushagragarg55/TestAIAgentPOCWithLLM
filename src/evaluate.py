"""Step 2: Evaluate agent traces with DeepEval agent metrics.

Reads results/agent_traces.json, runs three metrics per trace, prints a
per-tier summary so you can see how quality separates across the three models.

Metrics used:
  - ToolCorrectnessMetric  (deterministic) — did the agent call the right tools?
  - GEval "Task Completion" (LLM-based)   — did the agent complete the user's task?
  - AnswerRelevancyMetric  (LLM-based)    — is the final answer relevant to the question?
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from deepeval.metrics import AnswerRelevancyMetric, GEval, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall

sys.path.insert(0, str(Path(__file__).parent))

from config import EvalConfig
from llm import DeepEvalProviderAdapter, ProviderFactory

ROOT = Path(__file__).resolve().parent.parent
TRACES_PATH = ROOT / "results" / "agent_traces.json"
RESULTS_PATH = ROOT / "results" / "eval_results.json"
TIERS = ("strong", "mid", "weak")


def build_judge() -> DeepEvalProviderAdapter:
    """Build the judge from the `judge` block of eval.yaml (any vendor)."""
    return DeepEvalProviderAdapter(ProviderFactory.create(EvalConfig.load().judge()))


def build_metrics(judge: DeepEvalProviderAdapter) -> dict:
    return {
        "tool_correctness": ToolCorrectnessMetric(
            threshold=0.7,
            include_reason=True,
            # Scoring is deterministic, but include_reason=True uses this model to
            # write the reason — omit it and DeepEval falls back to an OpenAI default.
            model=judge,
        ),
        "task_completion": GEval(
            name="Task Completion",
            criteria=(
                "Evaluate whether the AI agent successfully completed the user's request. "
                "Consider whether the response directly addresses the user's need and "
                "aligns with what the expected output describes."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=0.7,
            model=judge,
            async_mode=False,
        ),
    }


def make_test_case(trace: dict) -> LLMTestCase:
    return LLMTestCase(
        input=trace["user_input"],
        actual_output=trace["final_output"],
        expected_output=trace["expected_output"],
        tools_called=[
            ToolCall(
                name=tc["name"],
                input_parameters=tc.get("args", {}),
                output=tc.get("output", ""),
            )
            for tc in trace["tool_calls"]
        ],
        expected_tools=[ToolCall(name=name) for name in trace["expected_tools"]],
    )


def safe_score(metric, key: str = "score") -> float | None:
    val = getattr(metric, key, None)
    return round(float(val), 3) if val is not None else None


def is_passed(metric) -> bool:
    passed = getattr(metric, "passed", None)
    if passed is not None:
        return bool(passed)
    score = getattr(metric, "score", None)
    threshold = getattr(metric, "threshold", 0.5)
    return bool(score is not None and score >= threshold)


def main() -> None:
    if not TRACES_PATH.exists():
        raise SystemExit(f"{TRACES_PATH} not found. Run generate_responses.py first.")

    traces = json.loads(TRACES_PATH.read_text())
    judge = build_judge()
    metrics = build_metrics(judge)

    results: list[dict] = []
    for trace in traces:
        test_case = make_test_case(trace)
        row: dict = {"id": trace["id"], "tier": trace["tier"], "model": trace["model"]}

        print(f"[s{trace['id']}] {trace['tier']:<6} evaluating ... ", end="", flush=True)
        for name, metric in metrics.items():
            try:
                metric.measure(test_case)
                row[name] = safe_score(metric)
                row[f"{name}_pass"] = is_passed(metric)
                row[f"{name}_reason"] = getattr(metric, "reason", None)
            except Exception as e:
                print(f"\n  WARNING [{name}]: {e}")
                row[name] = None
                row[f"{name}_pass"] = False
                row[f"{name}_reason"] = str(e)

        def fmt(score: float | None) -> str:
            return f"{score:.2f}" if score is not None else "?"

        print(
            f"tool={fmt(row.get('tool_correctness'))}  "
            f"task={fmt(row.get('task_completion'))}  "
            f"relevancy={fmt(row.get('answer_relevancy'))}"
        )
        results.append(row)

    # ── Per-tier summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("AGENT EVALUATION RESULTS BY TIER")
    print("=" * 70)
    print(f"{'Tier':<8} {'Tool Corr':>11} {'Task Comp':>11} {'Ans Rel':>9} {'Pass%':>7}")
    print("-" * 70)

    tier_summary: dict = {}
    for tier in TIERS:
        tier_rows = [r for r in results if r["tier"] == tier]
        if not tier_rows:
            continue

        def mean(key: str) -> float:
            vals = [r[key] for r in tier_rows if r.get(key) is not None]
            return sum(vals) / len(vals) if vals else float("nan")

        def pass_rate(key: str) -> float:
            return sum(1 for r in tier_rows if r.get(key)) / len(tier_rows)

        tier_summary[tier] = {
            "tool_correctness": round(mean("tool_correctness"), 3),
            "task_completion": round(mean("task_completion"), 3),
            "answer_relevancy": round(mean("answer_relevancy"), 3),
            "pass_rate": round(pass_rate("task_completion_pass"), 3),
        }
        print(
            f"{tier:<8} "
            f"{tier_summary[tier]['tool_correctness']:>11.3f} "
            f"{tier_summary[tier]['task_completion']:>11.3f} "
            f"{tier_summary[tier]['answer_relevancy']:>9.3f} "
            f"{tier_summary[tier]['pass_rate']:>7.0%}"
        )

    # ── Biggest tool failures ─────────────────────────────────────────────────
    print("\nWorst tool correctness scores (agent called wrong / no tools):")
    print("-" * 70)
    sorted_by_tool = sorted(
        [r for r in results if r.get("tool_correctness") is not None],
        key=lambda r: r["tool_correctness"],
    )
    for r in sorted_by_tool[:5]:
        trace = next(t for t in traces if t["id"] == r["id"] and t["tier"] == r["tier"])
        called = [tc["name"] for tc in trace["tool_calls"]] or ["none"]
        expected = trace["expected_tools"]
        print(
            f"  s{r['id']} {r['tier']:<6} score={r['tool_correctness']:.2f}  "
            f"called={called}  expected={expected}"
        )
        if r.get("tool_correctness_reason"):
            print(f"         reason: {r['tool_correctness_reason']}")

    # ── Persist results ───────────────────────────────────────────────────────
    output = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge.get_model_name(),
        "tier_summary": tier_summary,
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nSaved results to {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    # DeepEval/asyncio can leave a lingering thread-pool executor alive after
    # main() returns, which blocks normal interpreter shutdown. Everything
    # that matters (stdout, the results file) is already flushed/closed by
    # this point, so force an immediate, clean process exit.
    os._exit(0)
