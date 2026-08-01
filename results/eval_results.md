# Agent Evaluation Results

- **Judge model:** `qwen2:7b` (local, via Ollama)
- **Metrics:** Tool Correctness (deterministic), Task Completion (GEval), Answer Relevancy
- **Traces evaluated:** 30 (10 scenarios × 3 tiers: strong / mid / weak)
- **Run date:** 2026-08-01

## Summary by tier

| Tier   | Tool Correctness | Task Completion | Answer Relevancy | Pass % |
|--------|------------------:|-----------------:|-------------------:|-------:|
| strong |             0.650 |             0.860 |               0.663 |   100% |
| mid    |             0.850 |             0.810 |               0.670 |    90% |
| weak   |             0.000 |             0.000 |               0.450 |     0% |

Pass % is the task-completion pass rate (threshold 0.7).

## Per-trace scores

| Scenario | Tier   | Tool Correctness | Task Completion | Answer Relevancy |
|---------:|--------|------------------:|------------------:|--------------------:|
| 1  | strong | 1.00 | 0.90 | 0.67 |
| 1  | mid    | 1.00 | 1.00 | 0.67 |
| 1  | weak   | 0.00 | 0.00 | 0.50 |
| 2  | strong | 0.00 | 0.80 | 0.67 |
| 2  | mid    | 1.00 | 0.90 | 0.50 |
| 2  | weak   | 0.00 | 0.00 | 0.50 |
| 3  | strong | 1.00 | 1.00 | 0.50 |
| 3  | mid    | 1.00 | 1.00 | 0.67 |
| 3  | weak   | 0.00 | 0.00 | 0.50 |
| 4  | strong | 0.00 | 0.70 | 0.67 |
| 4  | mid    | 1.00 | 0.70 | 0.67 |
| 4  | weak   | 0.00 | 0.00 | 0.00 |
| 5  | strong | 1.00 | 1.00 | 1.00 |
| 5  | mid    | 0.00 | 0.80 | 1.00 |
| 5  | weak   | 0.00 | 0.00 | 0.50 |
| 6  | strong | 1.00 | 0.90 | 0.17 |
| 6  | mid    | 1.00 | 0.30 | 0.20 |
| 6  | weak   | 0.00 | 0.00 | 0.50 |
| 7  | strong | 0.00 | 0.70 | 1.00 |
| 7  | mid    | 1.00 | 0.90 | 0.67 |
| 7  | weak   | 0.00 | 0.00 | 0.50 |
| 8  | strong | 1.00 | 0.90 | 0.67 |
| 8  | mid    | 1.00 | 0.90 | 0.67 |
| 8  | weak   | 0.00 | 0.00 | 0.50 |
| 9  | strong | 1.00 | 0.90 | 0.50 |
| 9  | mid    | 1.00 | 0.80 | 0.67 |
| 9  | weak   | 0.00 | 0.00 | 0.50 |
| 10 | strong | 0.50 | 0.80 | 0.80 |
| 10 | mid    | 0.50 | 0.80 | 1.00 |
| 10 | weak   | 0.00 | 0.00 | 0.50 |

## Worst tool-correctness cases

- **s1 weak** — score 0.00, called `[none]`, expected `[lookup_order]`
- **s2 strong** — score 0.00, called `[none]`, expected `[check_refund_policy]`
- **s2 weak** — score 0.00, called `[none]`, expected `[check_refund_policy]`
- **s3 weak** — score 0.00, called `[none]`, expected `[search_faq]`
- **s4 strong** — score 0.00, called `[lookup_order]`, expected `[escalate_ticket]`

Every "weak" tier trace scored 0.00 on tool correctness — it never called any tool when one was expected, which also drives its task-completion score to 0 across the board.
