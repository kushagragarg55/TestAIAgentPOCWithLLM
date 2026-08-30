"""Backwards-compatible shim: `OllamaJudge` now wraps the provider layer.

Kept so existing imports (`from ollama_judge import OllamaJudge`) keep working.
New code should prefer building a judge from `eval.yaml`:

    from config import EvalConfig
    from llm import ProviderFactory, DeepEvalProviderAdapter
    judge = DeepEvalProviderAdapter(ProviderFactory.create(EvalConfig.load().judge()))
"""

from __future__ import annotations

from llm import DeepEvalProviderAdapter
from llm.providers import OllamaProvider

OLLAMA_HOST = "http://localhost:11434"
JUDGE_MODEL = "qwen2:7b"


class OllamaJudge(DeepEvalProviderAdapter):
    def __init__(self, model_name: str = JUDGE_MODEL, host: str = OLLAMA_HOST) -> None:
        super().__init__(OllamaProvider(model_name=model_name, host=host))
