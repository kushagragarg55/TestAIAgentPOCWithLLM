"""Agent-under-test layer: the thing being evaluated.

An `Agent` turns a user message (plus prior history) into an `AgentTurn`. It
holds an `LLMProvider` and a `ToolRegistry`, so the same agent code serves both
single-turn (empty history) and multi-turn (PR2) evaluation.
"""

from .agent import Agent, AgentTurn
from .support_agent import SUPPORT_SYSTEM_PROMPT, SupportAgent
from .tools import FunctionTool, Tool, ToolRegistry, build_support_registry

__all__ = [
    "Agent",
    "AgentTurn",
    "SupportAgent",
    "SUPPORT_SYSTEM_PROMPT",
    "Tool",
    "FunctionTool",
    "ToolRegistry",
    "build_support_registry",
]
