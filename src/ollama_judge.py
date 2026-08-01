"""Custom DeepEval LLM judge backed by a local Ollama model."""

import re
from typing import Optional, Type

import requests
from pydantic import BaseModel
from deepeval.models.base_model import DeepEvalBaseLLM

OLLAMA_HOST = "http://localhost:11434"
JUDGE_MODEL = "qwen2:7b"


class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = JUDGE_MODEL, host: str = OLLAMA_HOST):
        self._model_name = model_name
        self._host = host

    def load_model(self):
        return None

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        payload: dict = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        if schema is not None:
            payload["format"] = "json"

        response = requests.post(f"{self._host}/api/chat", json=payload, timeout=120)
        response.raise_for_status()
        text = response.json()["message"]["content"]

        if schema is None:
            return text

        # DeepEval passes the Pydantic class; validate the JSON response against it.
        try:
            return schema.model_validate_json(text)
        except Exception:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return schema.model_validate_json(match.group())
            raise ValueError(f"Cannot parse judge output as {schema.__name__}: {text[:300]}")

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        # DeepEval calls this in async_mode; delegate to sync for simplicity.
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return self._model_name
