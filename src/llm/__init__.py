"""Vendor-agnostic LLM layer.

Every model call in the project — the agent under test, the DeepEval judge,
and (in PR2) the conversation simulator — flows through `LLMProvider`. Swapping
vendors is a config change, not a code change: implement `LLMProvider`, register
it with `ProviderFactory`, and point `eval.yaml` at it.
"""

from .provider import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolSpec,
)
from .factory import ProviderFactory
from .adapter import DeepEvalProviderAdapter

__all__ = [
    "LLMMessage",
    "LLMProvider",
    "LLMResponse",
    "ToolCall",
    "ToolSpec",
    "ProviderFactory",
    "DeepEvalProviderAdapter",
]
