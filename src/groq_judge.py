"""Backwards-compatible shim: `GroqJudge` now wraps the provider layer.

Kept so existing imports (`from groq_judge import GroqJudge`) keep working. The
Groq free-tier rate limiting that used to live here now lives in
`GroqProvider`; this shim just enables it. New code should prefer building a
judge from `eval.yaml` (set the `judge` block's vendor to `groq`).
"""

from __future__ import annotations

from llm import DeepEvalProviderAdapter
from llm.providers import GroqProvider

JUDGE_MODEL = "llama-3.3-70b-versatile"

# Groq free-tier limits for llama-3.3-70b-versatile.
MAX_REQUESTS_PER_MINUTE = 30
MAX_TOKENS_PER_MINUTE = 12_000
MAX_COMPLETION_TOKENS = 512


class GroqJudge(DeepEvalProviderAdapter):
    def __init__(self, model_name: str = JUDGE_MODEL) -> None:
        provider = GroqProvider(
            model_name=model_name,
            timeout_s=30.0,
            max_retries=2,
            max_tokens=MAX_COMPLETION_TOKENS,
            rate_limit={
                "max_requests_per_minute": MAX_REQUESTS_PER_MINUTE,
                "max_tokens_per_minute": MAX_TOKENS_PER_MINUTE,
                "max_completion_tokens": MAX_COMPLETION_TOKENS,
            },
        )
        super().__init__(provider)
