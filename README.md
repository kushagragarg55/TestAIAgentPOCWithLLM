# LLM-as-a-Judge POC — Agent Metrics with DeepEval

A proof-of-concept that benchmarks three LLM agents of different capability
tiers on 10 customer-support scenarios, then automatically scores their
behavior with [DeepEval](https://github.com/confident-ai/deepeval)'s
agent-focused metrics. It's a small, self-contained pipeline for answering a
question that comes up a lot when picking a model for an agent: *"how much
quality do I actually give up if I use a cheaper/faster model instead of the
biggest one?"*

Two independent LLM roles are involved, and they're deliberately decoupled:

- **The agents being tested** — three different Groq-hosted models, each
  wired up with the same tools and system prompt, answering the same 10
  scenarios.
- **The judge** — a separate LLM that reads each agent's transcript and
  scores it. Running locally via [Ollama](https://ollama.com), so grading
  doesn't compete with the agents themselves for API quota.

## How it works

```
data/scenarios.json                results/agent_traces.json           results/eval_results.json
        │                                    │                                    │
        ▼                                    ▼                                    ▼
┌──────────────────────┐          ┌──────────────────────┐          ┌──────────────────────┐
│ generate_responses.py│  ──30──▶ │   agent transcripts   │  ──30──▶ │  evaluate.py (judge)  │
│ (3 models × 10 tasks) │  traces  │ (tool calls + output) │  traces  │  scores + tier summary│
└──────────────────────┘          └──────────────────────┘          └──────────────────────┘
```

### Step 1 — Generate agent traces (`src/generate_responses.py`)

Each of 10 customer-support scenarios (`data/scenarios.json`) is sent to
three Groq models acting as a **customer-support agent** with four mock
tools available:

| Tool | Purpose |
|---|---|
| `lookup_order` | order status / tracking |
| `check_refund_policy` | return policy by product category |
| `search_faq` | store hours, shipping times, etc. |
| `escalate_ticket` | hand off to a human, with priority |

The tools don't hit a real backend — `MOCK_TOOL_RESULTS` returns canned,
deterministic strings so every model tool call gets identical tool output,
keeping the comparison fair (any quality difference comes from the model,
not from different tool data). Each scenario is a two-turn agent loop: the
model picks a tool (or doesn't), the mock result is fed back in, and the
model produces its final answer. Everything — which tools were called, with
what arguments, and the final response — is captured into
`results/agent_traces.json` (30 rows: 10 scenarios × 3 tiers).

**The three tiers**, chosen to span very different capability levels while
staying on Groq's free tier:

| Tier | Model | Expected behavior |
|---|---|---|
| Strong | `llama-3.3-70b-versatile` | Picks the right tool, gives accurate, well-formed answers |
| Mid | `llama-3.1-8b-instant` | Usually right tool, occasional gaps |
| Weak | `gemma2-9b-it` | Different model family entirely — tool-calling behavior differs noticeably from the Llama models |

(`llama-3.2-1b-preview`, the original "weak" pick, was decommissioned by
Groq in April 2025 — swapped for `gemma2-9b-it`, which is small but not
directly Llama-family, so it's a useful contrast rather than "same model,
fewer parameters.")

### Step 2 — Score the traces (`src/evaluate.py`)

Every trace is scored on three metrics:

| Metric | Type | What it checks |
|---|---|---|
| `ToolCorrectnessMetric` | Deterministic | Did the agent call the tools the scenario expected? |
| `GEval "Task Completion"` | LLM-judged | Did the response actually resolve the user's request? |
| `AnswerRelevancyMetric` | LLM-judged | Is the final answer on-topic for the question asked? |

The two LLM-judged metrics need a model to do the judging — that's the
`GroqJudge` / `OllamaJudge` classes described below. Results print as a
per-tier summary table (mean score + pass rate per tier — expected to trend
`strong > mid > weak`), a list of the worst tool-correctness cases to
inspect by hand, and are also persisted to `results/eval_results.json` for
every run plus a human-readable snapshot in `results/eval_results.md`.

## The judge: why it moved from Groq to local Ollama

The first version used a custom `GroqJudge` (`src/groq_judge.py`) — the
same model family as the "strong" agent, calling back into Groq's API to
grade every trace. That works, but it burns through Groq's free-tier quota
*fast*: on top of the 30 agent-generation calls, judging 30 traces on 3
metrics each is on the order of 100+ extra LLM calls, some of which
internally issue several sub-calls per metric (decomposing statements,
generating verdicts, writing a reason). Free-tier Groq enforces three
separate caps on `llama-3.3-70b-versatile` — requests/minute, tokens/minute,
*and* tokens/day — and the daily cap (100K tokens) turned out to be the real
bottleneck: a few iterations of "run it, hit a bug, fix it, run it again"
during development was enough to exhaust the entire day's budget, at which
point every further call 429s immediately regardless of how well-paced the
requests are.

`GroqJudge` still exists in the repo (with client reuse, a bounded timeout,
and a request+token sliding-window limiter, since those are good practice
regardless), but `evaluate.py` now defaults to `OllamaJudge`
(`src/ollama_judge.py`), which sends the same DeepEval judging prompts to a
locally-running Ollama model instead. Same `DeepEvalBaseLLM` interface, same
metrics, same scoring logic — the only thing that changed is where the
judge model runs. Running locally means:

- No rate limits, no daily token cap — you can re-run the eval as many
  times as you want while iterating.
- No API key needed for judging (Step 2). Step 1 still calls the real Groq
  API to generate agent traces, so you do need a Groq key for that part.
- A quality trade-off: the default judge model, `qwen2:7b`, is much smaller
  than `llama-3.3-70b-versatile`. It's serviceable for a POC, but if you're
  using this for anything higher-stakes, swap in a bigger local model (or
  point `OllamaJudge`/`GroqJudge` at whatever you trust more) and spot-check
  its reasoning on a few traces.

## Setup

1. **Groq API key** (needed for Step 1 — generating agent traces):
   get a free key at `console.groq.com` (no credit card required), then:
   ```bash
   cp .env.example .env
   # open .env and paste your GROQ_API_KEY
   ```
2. **Ollama** (needed for Step 2 — judging, using the default local judge):
   ```bash
   # install from https://ollama.com, then:
   ollama pull qwen2:7b
   ```
3. **Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to run

```bash
python src/generate_responses.py   # Step 1: generate 30 agent traces
python src/evaluate.py             # Step 2: score them, print + save results
```

Run them in that order — Step 2 reads `results/agent_traces.json`, which
Step 1 produces.

## Files

```
.
├── data/
│   └── scenarios.json            # 10 agent scenarios: input, expected output, expected tools
├── src/
│   ├── generate_responses.py     # Step 1: run 3 agents (Groq) across 10 scenarios, capture traces
│   ├── groq_judge.py              # DeepEvalBaseLLM wrapper around Groq (rate-limited, unused by default)
│   ├── ollama_judge.py           # DeepEvalBaseLLM wrapper around local Ollama (default judge)
│   └── evaluate.py               # Step 2: score traces on 3 DeepEval metrics, persist results
├── results/
│   ├── agent_traces.json         # Step 1 output (gitignored, regenerated each run)
│   ├── eval_results.json         # Step 2 output (gitignored, regenerated each run)
│   └── eval_results.md           # Checked-in snapshot of one full evaluation run
├── requirements.txt
├── .env.example
└── README.md
```

## Sample findings (from a run with `qwen2:7b` as judge)

| Tier | Tool Correctness | Task Completion | Answer Relevancy | Pass % |
|---|---|---|---|---|
| Strong | 0.650 | 0.860 | 0.663 | 100% |
| Mid | 0.850 | 0.810 | 0.670 | 90% |
| Weak | 0.000 | 0.000 | 0.450 | 0% |

The clearest signal: every "weak"-tier trace scored 0.00 on tool
correctness — `gemma2-9b-it` never called a tool at all when the scenario
expected one, which drags its task-completion score to 0 across the board
even though its raw text answers were often still topically relevant
(hence a non-zero answer-relevancy score). That's a good illustration of
why tool-calling correctness and answer relevancy need to be scored
separately — a fluent, on-topic answer that skipped the required lookup is
still a failed interaction. Full per-trace numbers are in
`results/eval_results.md`.

## Notes / things worth knowing if you extend this

- `evaluate.py` targets Python 3.9 compatibility (`from __future__ import
  annotations` at the top handles the `float | None` syntax); if you're on
  3.10+ you don't need to think about this at all.
- The script force-exits with `os._exit(0)` at the very end. DeepEval's
  async metric internals can leave a lingering thread pool alive after
  `main()` returns, which otherwise stalls normal interpreter shutdown —
  everything that matters (stdout, the results file) is flushed/written
  before that call, so it's a safe, deliberate exit rather than a crash
  workaround.
- Mock tool results are intentionally static per tool (not per-scenario
  randomized) so that scenario-to-scenario differences in agent behavior
  are attributable to the model, not to varying tool output.
