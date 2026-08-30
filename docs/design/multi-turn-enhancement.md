# Multi-Turn Evaluation — Enhancement Design (UML)

> Status: **Proposed** · Owner: eval-poc · Date: 2026-08-30
>
> This document proposes the architecture for adding **multi-turn (conversational)
> evaluation** to the existing single-turn LLM-as-judge POC, under three hard
> constraints:
>
> 1. **Backwards compatible** — the current single-turn pipeline keeps working, unchanged, as one *strategy* inside the new framework.
> 2. **Interface-first / scalable** — new capabilities plug into abstract base classes, not `if/else` chains.
> 3. **Vendor-agnostic LLM calls** — every LLM call (agent-under-test *and* judge *and* user-simulator) goes through one `LLMProvider` interface, so swapping Groq → OpenAI/Anthropic/Bedrock is a **config change**, not a code change.
>
> **Decisions locked in (2026-08-30):** per-role config via **`eval.yaml`**; multi-turn user simulation **delegated to DeepEval's `ConversationSimulator`** (wrapped behind our strategy); shipped as **two PRs** (provider refactor first, multi-turn second). See §10.

---

## 1. Where we are today (baseline)

The current code is a clean single-turn benchmark, but vendor coupling and the
test-case shape are baked directly into the scripts:

```mermaid
flowchart LR
  SC["data/scenarios.json<br/>(single-turn goldens)"] --> GR["generate_responses.py<br/>hardcoded Groq client"]
  GR --> TR["results/agent_traces.json"]
  TR --> EV["evaluate.py<br/>LLMTestCase + 3 metrics"]
  EV --> JG["OllamaJudge / GroqJudge<br/>(two near-duplicate wrappers)"]
  EV --> RES["results/*.json / *.md"]

  classDef pain fill:#5b2333,stroke:#c05575,color:#ffd9e2;
  class GR,JG pain
```

**Coupling to remove (highlighted):**

- `generate_responses.py` instantiates `groq.Groq` directly and speaks the Groq/OpenAI chat-completions shape inline.
- `OllamaJudge` and `GroqJudge` are two separate `DeepEvalBaseLLM` wrappers that duplicate retry/timeout/model-name logic — vendor choice is hardwired by *which class you import*.
- The test case is always `LLMTestCase`; there is no seam for `ConversationalTestCase`.

---

## 2. Target architecture — layered packages

Six layers, each depending only on the layer(s) below it. The **LLM layer** is
the single choke point for all model traffic.

```mermaid
flowchart TD
  subgraph L6["orchestration"]
    PIPE["EvaluationPipeline"]
    REP["ResultsReporter(s)"]
  end
  subgraph L5["evaluation"]
    STRAT["EvaluationStrategy<br/>(SingleTurn / MultiTurn)"]
    TCB["TestCaseBuilder"]
    MREG["MetricRegistry"]
  end
  subgraph L4["simulation (multi-turn only)"]
    DRV["ConversationDriver"]
    USIM["UserSimulator"]
  end
  subgraph L3["agent"]
    AG["Agent"]
    TOOLS["ToolRegistry / Tool"]
  end
  subgraph L2["domain"]
    SCN["Scenario model<br/>(SingleTurn / Conversational)"]
    LOAD["ScenarioLoader"]
  end
  subgraph L1["llm (vendor-agnostic choke point)"]
    PROV["LLMProvider"]
    FAC["ProviderFactory"]
    ADAPT["DeepEvalProviderAdapter"]
  end
  CFG["config: ProviderConfig / EvalConfig"]

  PIPE --> STRAT --> TCB
  PIPE --> MREG
  PIPE --> REP
  PIPE --> LOAD --> SCN
  STRAT --> DRV --> USIM
  STRAT --> AG --> TOOLS
  USIM --> PROV
  AG --> PROV
  MREG --> ADAPT --> PROV
  FAC --> PROV
  CFG --> FAC
  PIPE --> CFG

  classDef choke fill:#12324a,stroke:#4a90c0,color:#d6ecff;
  class PROV,FAC,ADAPT choke
```

Key idea: **the same `LLMProvider` powers three roles** — the agent under
test, the DeepEval judge (via `DeepEvalProviderAdapter`), and the user
simulator. One place to add a vendor.

---

## 3. Class diagram — LLM provider layer (vendor abstraction)

This is the core of "easy to change LLM vendor". Everything above depends on
the `LLMProvider` **interface**; concrete vendors are registered with a
factory and selected by config.

```mermaid
classDiagram
  direction LR

  class LLMMessage {
    +role: str
    +content: str
    +tool_calls: list~ToolCall~
    +tool_call_id: str
  }
  class ToolSpec {
    +name: str
    +description: str
    +parameters: dict
  }
  class ToolCall {
    +id: str
    +name: str
    +arguments: dict
  }
  class LLMResponse {
    +content: str
    +tool_calls: list~ToolCall~
    +raw: Any
    +finish_reason: str
  }

  class LLMProvider {
    <<abstract>>
    +model_name: str
    +chat(messages, tools, **params) LLMResponse
    +generate(prompt) str
    +a_generate(prompt) str
  }

  class GroqProvider
  class OpenAIProvider
  class AnthropicProvider
  class OllamaProvider

  class ProviderFactory {
    -registry: dict~str, type~
    +register(name, cls)$
    +create(config: ProviderConfig)$ LLMProvider
  }
  class ProviderConfig {
    +vendor: str
    +model: str
    +api_key_env: str
    +params: dict
    +timeout_s: float
  }

  class DeepEvalProviderAdapter {
    -provider: LLMProvider
    +generate(prompt) str
    +a_generate(prompt) str
    +get_model_name() str
    +load_model()
  }
  class DeepEvalBaseLLM {
    <<external>>
  }

  LLMProvider <|-- GroqProvider
  LLMProvider <|-- OpenAIProvider
  LLMProvider <|-- AnthropicProvider
  LLMProvider <|-- OllamaProvider
  ProviderFactory ..> LLMProvider : creates
  ProviderFactory ..> ProviderConfig : reads
  DeepEvalBaseLLM <|-- DeepEvalProviderAdapter
  DeepEvalProviderAdapter o-- LLMProvider : wraps
  LLMProvider ..> LLMResponse : returns
  LLMProvider ..> LLMMessage : consumes
  LLMResponse o-- ToolCall
  LLMMessage o-- ToolCall
```

**Adding a new vendor** = implement `LLMProvider` + one line
`ProviderFactory.register("bedrock", BedrockProvider)` + point config at it. No
caller changes.

**Backwards-compat shims** (kept so existing imports don't break):

```mermaid
classDiagram
  direction LR
  class DeepEvalProviderAdapter
  class OllamaJudge {
    <<deprecated shim>>
  }
  class GroqJudge {
    <<deprecated shim>>
  }
  DeepEvalProviderAdapter <|-- OllamaJudge
  DeepEvalProviderAdapter <|-- GroqJudge
  note for OllamaJudge "constructs adapter with\nProviderConfig(vendor='ollama')"
```

---

## 4. Class diagram — domain, agent & tools

The `Scenario` hierarchy is what makes single-turn and multi-turn coexist. The
loader auto-detects the JSON schema, so the **existing `scenarios.json` loads
unchanged** as `SingleTurnScenario`.

```mermaid
classDiagram
  direction TB

  class Scenario {
    <<abstract>>
    +id: int
    +description: str
    +kind() ScenarioKind
  }
  class SingleTurnScenario {
    +user_input: str
    +expected_output: str
    +expected_tools: list~str~
  }
  class ConversationalScenario {
    +scenario: str
    +expected_outcome: str
    +persona: Persona
    +max_turns: int
  }
  class Persona {
    +characteristics: str
  }
  class ScenarioLoader {
    +load(path) list~Scenario~
    -detect_kind(record) ScenarioKind
  }

  Scenario <|-- SingleTurnScenario
  Scenario <|-- ConversationalScenario
  ConversationalScenario o-- Persona
  ScenarioLoader ..> Scenario : builds

  class Agent {
    <<abstract>>
    +system_prompt: str
    +respond(history: list~Turn~, user_input: str) AgentTurn
  }
  class SupportAgent
  class AgentTurn {
    +content: str
    +tool_calls: list~ToolCall~
  }
  class Tool {
    <<abstract>>
    +spec: ToolSpec
    +execute(args: dict) str
  }
  class ToolRegistry {
    +register(tool: Tool)
    +get(name) Tool
    +specs() list~ToolSpec~
    +execute(name, args) str
  }

  Agent <|-- SupportAgent
  Agent o-- LLMProvider : uses
  Agent o-- ToolRegistry : uses
  Agent ..> AgentTurn : returns
  ToolRegistry o-- Tool
```

`Agent.respond()` takes conversation `history` — a single-turn run just passes
an empty history, so the **same agent code serves both modes**.

---

## 5. Class diagram — evaluation strategies & orchestration

The `EvaluationStrategy` is the polymorphic seam that keeps single-turn intact
while adding multi-turn beside it.

```mermaid
classDiagram
  direction TB

  class EvaluationStrategy {
    <<abstract>>
    +build_test_case(scenario, agent) TestCase
    +default_metric_names() list~str~
  }
  class SingleTurnStrategy {
    +build_test_case(...) LLMTestCase
  }
  class MultiTurnStrategy {
    -simulator: ConversationSimulator
    +build_test_case(...) ConversationalTestCase
  }

  class ConversationSimulator {
    <<external · DeepEval>>
    +simulate(goldens, max_turns) list~ConversationalTestCase~
  }
  class ModelCallbackAdapter {
    -agent: Agent
    +__call__(input, turns, thread_id) Turn
  }

  class MetricRegistry {
    -builders: dict~str, callable~
    +register(name, builder)$
    +build(names, judge) list~Metric~
  }
  class TestCaseBuilder {
    +from_single_turn(scenario, agent_turn) LLMTestCase
    +from_conversation(scenario, conversation) ConversationalTestCase
  }

  class EvaluationPipeline {
    -loader: ScenarioLoader
    -factory: ProviderFactory
    -strategy: EvaluationStrategy
    -metrics: MetricRegistry
    -judge: DeepEvalProviderAdapter
    -reporters: list~ResultsReporter~
    +run() EvaluationReport
  }
  class ResultsReporter {
    <<abstract>>
    +write(report: EvaluationReport)
  }
  class JsonReporter
  class MarkdownReporter
  class ConsoleReporter

  EvaluationStrategy <|-- SingleTurnStrategy
  EvaluationStrategy <|-- MultiTurnStrategy
  MultiTurnStrategy o-- ConversationSimulator : delegates to
  ConversationSimulator ..> ModelCallbackAdapter : drives
  ModelCallbackAdapter o-- Agent : wraps
  EvaluationStrategy ..> TestCaseBuilder
  EvaluationPipeline o-- EvaluationStrategy
  EvaluationPipeline o-- MetricRegistry
  EvaluationPipeline o-- ResultsReporter
  ResultsReporter <|-- JsonReporter
  ResultsReporter <|-- MarkdownReporter
  ResultsReporter <|-- ConsoleReporter
```

---

## 6. Sequence — single-turn run (backwards-compatible path)

Reproduces today's behavior exactly, now expressed through the interfaces. Note
there is **no simulator** — history is empty.

```mermaid
sequenceDiagram
  autonumber
  participant P as EvaluationPipeline
  participant S as SingleTurnStrategy
  participant A as SupportAgent
  participant PR as LLMProvider (Groq)
  participant T as ToolRegistry
  participant M as Metric (via Judge adapter)

  P->>S: build_test_case(scenario, agent)
  S->>A: respond(history=[], user_input)
  A->>PR: chat(messages, tools)
  PR-->>A: LLMResponse(tool_calls)
  A->>T: execute(name, args)
  T-->>A: tool output
  A->>PR: chat(messages + tool result)
  PR-->>A: LLMResponse(final content)
  A-->>S: AgentTurn(content, tool_calls)
  S-->>P: LLMTestCase
  P->>M: measure(LLMTestCase)
  M-->>P: score / reason / passed
```

## 7. Sequence — multi-turn run (new path)

We **delegate** user role-play to DeepEval's `ConversationSimulator`. Our only
bridge into it is a `ModelCallbackAdapter` that wraps our vendor-agnostic
`Agent` — so the agent-under-test still runs through our `LLMProvider`, while
DeepEval owns the user-turn generation and the outcome/`max_turns` loop.

```mermaid
sequenceDiagram
  autonumber
  participant P as EvaluationPipeline
  participant S as MultiTurnStrategy
  participant CS as ConversationSimulator (DeepEval)
  participant CB as ModelCallbackAdapter
  participant A as SupportAgent
  participant PRa as LLMProvider (agent)
  participant M as Multi-turn Metric

  P->>S: build_test_case(conv_goldens, agent)
  S->>CB: wrap(agent) as model_callback
  S->>CS: simulate(goldens, max_turns, model_callback=CB)
  loop until expected_outcome reached or max_turns (DeepEval-owned)
    Note over CS: DeepEval generates the<br/>simulated user message
    CS->>CB: model_callback(input, turns, thread_id)
    CB->>A: respond(turns, input)
    A->>PRa: chat(...) [+ tools]
    PRa-->>A: LLMResponse
    A-->>CB: AgentTurn(content, tool_calls)
    CB-->>CS: Turn(role="assistant", content, tools_called)
  end
  CS-->>S: list~ConversationalTestCase~
  S-->>P: ConversationalTestCase(s)
  P->>M: measure(ConversationalTestCase)
  M-->>P: score / reason / passed
```

> Note: DeepEval's `ConversationSimulator` uses its **own** configured model to
> generate user turns. To keep that vendor-swappable too, we point it at a
> `DeepEvalProviderAdapter` built from the `simulator:` block of `eval.yaml` —
> so the choke point holds even for the delegated path.

---

## 8. How the three constraints are satisfied

| Constraint | Mechanism |
|---|---|
| **Backwards compatible** | `SingleTurnStrategy` + `SingleTurnScenario` reproduce today's pipeline; `ScenarioLoader` auto-detects the old JSON; `evaluate.py` / `generate_responses.py` become thin entrypoints that default to the single-turn strategy. Old `OllamaJudge`/`GroqJudge` imports keep working as deprecated shims. |
| **Scalable interfaces** | New metric = register a builder in `MetricRegistry`. New output format = subclass `ResultsReporter`. New eval mode = subclass `EvaluationStrategy`. New tool = subclass `Tool` + register. No edits to the pipeline. |
| **Vendor-agnostic LLM** | All model traffic flows through `LLMProvider`. Vendor selected by `ProviderConfig.vendor`; `ProviderFactory` constructs it. Judge reuses the same providers via `DeepEvalProviderAdapter`. New vendor = one class + one `register()` call. |

## 9. Proposed package layout

```
src/
  config.py                     # ProviderConfig, EvalConfig, load from env/yaml
  llm/
    provider.py                 # LLMProvider ABC + LLMMessage/LLMResponse/ToolSpec/ToolCall
    factory.py                  # ProviderFactory (registry)
    adapter.py                  # DeepEvalProviderAdapter + OllamaJudge/GroqJudge shims
    providers/
      groq_provider.py
      ollama_provider.py
      openai_provider.py        # future
      anthropic_provider.py     # future
  agent/
    agent.py                    # Agent ABC, AgentTurn
    support_agent.py            # SupportAgent
    tools.py                    # Tool ABC, ToolRegistry, mock support tools
  scenarios/
    models.py                   # Scenario/SingleTurnScenario/ConversationalScenario/Persona
    loader.py                   # ScenarioLoader (schema auto-detect)
  simulation/
    callback_adapter.py         # ModelCallbackAdapter: wraps Agent as DeepEval model_callback
  evaluation/
    strategy.py                 # EvaluationStrategy, SingleTurnStrategy, MultiTurnStrategy
    testcase_builder.py         # TestCaseBuilder
    metrics.py                  # MetricRegistry
    pipeline.py                 # EvaluationPipeline
    reporting.py                # ResultsReporter + Json/Markdown/Console
  generate_responses.py         # thin entrypoint (single-turn default) — kept
  evaluate.py                   # thin entrypoint (single-turn default) — kept

data/
  scenarios.json                # existing single-turn goldens (unchanged)
  conversations.json            # new conversational goldens

eval.yaml                       # per-role provider config (agent / judge / simulator)
```

Example `eval.yaml`:

```yaml
agent:
  vendor: groq
  model: llama-3.3-70b-versatile
judge:
  vendor: ollama
  model: qwen2:7b
simulator:
  vendor: groq
  model: llama-3.1-8b-instant
defaults:
  timeout_s: 30
  temperature: 0.0
```

## 10. Sign-off decisions (2026-08-30)

1. **Config format** — ✅ **`eval.yaml`**, per-role provider blocks (agent / judge / simulator each select vendor + model). `ProviderConfig` is built from each block; env still supplies secrets via `api_key_env`.
2. **Simulator** — ✅ **Delegate to DeepEval's `ConversationSimulator`**, wrapped behind `MultiTurnStrategy` via a `ModelCallbackAdapter`. The simulator's own user-turn model is pointed at a `DeepEvalProviderAdapter` from the `simulator:` config, so it stays vendor-swappable.
3. **Rollout** — ✅ **Two PRs.**
   - **PR1 — provider refactor, zero behavior change:** introduce `llm/` (provider, factory, adapter), `config.py` + `eval.yaml`, `agent/`, `scenarios/`; route existing single-turn pipeline through `SingleTurnStrategy`; keep `OllamaJudge`/`GroqJudge` as shims. Verify identical outputs against the current `results/eval_results.md`.
   - **PR2 — multi-turn:** add `MultiTurnStrategy` + `ModelCallbackAdapter`, `data/conversations.json` (ConversationalGoldens), multi-turn metrics in `MetricRegistry`, reporting for conversational results.

## 11. Next step

Design is signed off. Ready to start **PR1** (LLM provider abstraction + backwards-compatible refactor, no behavior change) on a feature branch.
