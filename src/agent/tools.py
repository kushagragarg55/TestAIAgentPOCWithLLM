"""Pluggable tools for the agent under test.

A `Tool` bundles a vendor-neutral `ToolSpec` (what the model sees) with an
`execute()` (what actually runs). `ToolRegistry` is the collection the agent
hands to its provider and dispatches calls through. The mock support tools
return canned, deterministic strings so behavior differences between agent
models are attributable to the model, not to varying tool output.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List

from llm import ToolSpec


class Tool(ABC):
    spec: ToolSpec

    @abstractmethod
    def execute(self, args: Dict) -> str:
        raise NotImplementedError


class FunctionTool(Tool):
    """A `Tool` backed by a plain callable."""

    def __init__(self, spec: ToolSpec, fn: Callable[[Dict], str]) -> None:
        self.spec = spec
        self._fn = fn

    def execute(self, args: Dict) -> str:
        return self._fn(args)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> "ToolRegistry":
        self._tools[tool.spec.name] = tool
        return self

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def specs(self) -> List[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def execute(self, name: str, args: Dict) -> str:
        tool = self._tools.get(name)
        return tool.execute(args) if tool else f"Unknown tool: {name}"


# ── Mock customer-support tools ───────────────────────────────────────────────

_SUPPORT_TOOLS: List[FunctionTool] = [
    FunctionTool(
        ToolSpec(
            name="lookup_order",
            description="Look up the current status and tracking info for a customer order.",
            parameters={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. ORD-7891"}
                },
                "required": ["order_id"],
            },
        ),
        lambda a: (
            f"Order {a.get('order_id', 'unknown')}: Status=In Transit, "
            "Carrier=FedEx, Est. Delivery=Tomorrow by 5pm."
        ),
    ),
    FunctionTool(
        ToolSpec(
            name="check_refund_policy",
            description="Retrieve the return/refund policy for a product category.",
            parameters={
                "type": "object",
                "properties": {
                    "product_category": {
                        "type": "string",
                        "description": "Product category: electronics, clothing, furniture, etc.",
                    }
                },
                "required": ["product_category"],
            },
        ),
        lambda a: (
            f"Return policy for {a.get('product_category', 'items')}: "
            "30-day returns with receipt. Electronics require original packaging. "
            "Clothing must have tags attached."
        ),
    ),
    FunctionTool(
        ToolSpec(
            name="search_faq",
            description="Search the FAQ knowledge base to answer a common customer question.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or question to search for"}
                },
                "required": ["query"],
            },
        ),
        lambda a: (
            f"FAQ — '{a.get('query', '')}': "
            "Store hours Mon-Sat 9am-9pm, Sun 10am-6pm. "
            "Standard shipping 5-7 business days. "
            "International shipping available to 40+ countries."
        ),
    ),
    FunctionTool(
        ToolSpec(
            name="escalate_ticket",
            description="Escalate a customer issue to a human support agent.",
            parameters={
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short description of the issue"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Urgency level",
                    },
                },
                "required": ["reason", "priority"],
            },
        ),
        lambda a: (
            f"Ticket escalated. Priority={a.get('priority', 'medium')}. "
            f"Reason: {a.get('reason', 'unspecified')}. "
            "Agent will contact customer within 1 business day."
        ),
    ),
]


def build_support_registry() -> ToolRegistry:
    """Build the registry of mock customer-support tools."""
    registry = ToolRegistry()
    for tool in _SUPPORT_TOOLS:
        registry.register(tool)
    return registry
