"""Customer-support agent under test.

Preserves the original single agentic turn: the model optionally calls tool(s),
the mock results are fed back, and it produces a final answer. If the provider
rejects the `tools=` parameter (a model without tool support), it falls back to
a plain-text completion — same behavior as the original `run_agent`.
"""

from __future__ import annotations

from typing import List, Optional

from llm import LLMMessage, LLMProvider

from .agent import Agent, AgentTurn
from .tools import ToolRegistry

SUPPORT_SYSTEM_PROMPT = (
    "You are a helpful customer support agent. "
    "Always use the available tools to look up information before responding. "
    "Call the most appropriate tool(s) first, then give a clear answer based on the result."
)


class SupportAgent(Agent):
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        system_prompt: str = SUPPORT_SYSTEM_PROMPT,
        max_tokens_first: int = 512,
        max_tokens_final: int = 400,
    ) -> None:
        self._provider = provider
        self._tools = tools
        self._system_prompt = system_prompt
        self._max_tokens_first = max_tokens_first
        self._max_tokens_final = max_tokens_final

    def respond(self, history: Optional[List[LLMMessage]], user_input: str) -> AgentTurn:
        base: List[LLMMessage] = [LLMMessage(role="system", content=self._system_prompt)]
        base.extend(history or [])
        base.append(LLMMessage(role="user", content=user_input))

        try:
            resp = self._provider.chat(
                list(base), tools=self._tools.specs(), max_tokens=self._max_tokens_first
            )

            if resp.tool_calls:
                messages = list(base)
                messages.append(
                    LLMMessage(role="assistant", content=resp.content, tool_calls=resp.tool_calls)
                )
                outputs: List[str] = []
                for tc in resp.tool_calls:
                    output = self._tools.execute(tc.name, tc.arguments)
                    outputs.append(output)
                    messages.append(
                        LLMMessage(role="tool", content=output, tool_call_id=tc.id)
                    )
                # Second turn: final response grounded in the tool results.
                final = self._provider.chat(messages, max_tokens=self._max_tokens_final)
                return AgentTurn(
                    content=final.content,
                    tool_calls=resp.tool_calls,
                    tool_outputs=outputs,
                )

            # Model responded without calling any tools.
            return AgentTurn(content=resp.content)

        except Exception:
            # Model doesn't support tool calling — fall back to plain text.
            try:
                fallback = self._provider.chat(list(base), max_tokens=self._max_tokens_final)
                return AgentTurn(content=fallback.content)
            except Exception as e2:
                return AgentTurn(content=f"[ERROR: {e2}]")
