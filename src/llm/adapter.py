"""Adapter that presents any `LLMProvider` as a DeepEval judge model.

DeepEval metrics expect a `DeepEvalBaseLLM` whose `generate(prompt, schema)`
returns either raw text (schema=None) or a validated Pydantic instance. This
adapter wraps a vendor-agnostic `LLMProvider` and centralizes the JSON
schema-validation-and-repair that used to be duplicated across `OllamaJudge`
and `GroqJudge`.
"""

from __future__ import annotations

import re
from typing import Optional, Type

from deepeval.models.base_model import DeepEvalBaseLLM
from pydantic import BaseModel

from .provider import LLMProvider


def parse_into_schema(text: str, schema: Type[BaseModel]) -> BaseModel:
    """Validate `text` as `schema`, repairing to the first JSON object on failure."""
    try:
        return schema.model_validate_json(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return schema.model_validate_json(match.group())
        raise ValueError(f"Cannot parse judge output as {schema.__name__}: {text[:300]}")


class DeepEvalProviderAdapter(DeepEvalBaseLLM):
    """Wrap an `LLMProvider` so DeepEval metrics can use it as a judge."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def load_model(self) -> LLMProvider:
        return self._provider

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        text = self._provider.generate(prompt, json_mode=schema is not None)
        if schema is None:
            return text
        return parse_into_schema(text, schema)

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        # DeepEval calls this in async_mode; delegate to sync for simplicity.
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return self._provider.model_name
