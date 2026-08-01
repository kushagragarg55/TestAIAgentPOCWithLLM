"""Custom DeepEval LLM judge backed by Groq's llama-3.3-70b."""

import os
import re
import time
from collections import deque
from typing import Optional, Type

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from deepeval.models.base_model import DeepEvalBaseLLM

load_dotenv()

JUDGE_MODEL = "llama-3.3-70b-versatile"

# Groq free-tier limits for llama-3.3-70b-versatile.
MAX_REQUESTS_PER_MINUTE = 30
MAX_TOKENS_PER_MINUTE = 12_000
MAX_COMPLETION_TOKENS = 512


class _SlidingWindowRateLimiter:
    """Paces calls to stay under a request-count and a token-count budget per rolling window."""

    def __init__(self, max_requests: int, max_tokens: int, window_seconds: float = 60.0):
        self._max_requests = max_requests
        self._max_tokens = max_tokens
        self._window = window_seconds
        self._events: deque = deque()  # (timestamp, tokens)

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] > self._window:
            self._events.popleft()

    def wait_for_slot(self, estimated_tokens: int) -> None:
        while True:
            now = time.monotonic()
            self._prune(now)
            request_count = len(self._events)
            token_count = sum(tokens for _, tokens in self._events)
            if request_count < self._max_requests and token_count + estimated_tokens <= self._max_tokens:
                return
            sleep_for = self._window - (now - self._events[0][0]) + 0.1
            time.sleep(max(sleep_for, 0.1))

    def record(self, tokens: int) -> None:
        self._events.append((time.monotonic(), tokens))


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = JUDGE_MODEL):
        self._model_name = model_name
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=30.0, max_retries=2)
        self._limiter = _SlidingWindowRateLimiter(MAX_REQUESTS_PER_MINUTE, MAX_TOKENS_PER_MINUTE)

    def load_model(self) -> Groq:
        return self._client

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        client = self.load_model()
        kwargs: dict = dict(
            model=self._model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=MAX_COMPLETION_TOKENS,
        )
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        # Rough pre-call estimate (chars/4) since we don't know exact prompt
        # tokens until the response comes back with real usage numbers.
        estimated_tokens = len(prompt) // 4 + MAX_COMPLETION_TOKENS
        self._limiter.wait_for_slot(estimated_tokens)

        response = client.chat.completions.create(**kwargs)
        actual_tokens = getattr(response.usage, "total_tokens", None) or estimated_tokens
        self._limiter.record(actual_tokens)

        text = response.choices[0].message.content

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
