"""Step 1: Run each scenario through 3 chatbot agents using tool calling.

Each model acts as a customer-support agent with 4 tools available.
Outputs results/agent_traces.json — one row per (scenario, model) pair.
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CHATBOTS = {
    "strong": "llama-3.3-70b-versatile",
    "mid": "llama-3.1-8b-instant",
    "weak": "gemma2-9b-it",          # llama-3.2-1b-preview was decommissioned Apr 2025
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up the current status and tracking info for a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. ORD-7891"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_policy",
            "description": "Retrieve the return/refund policy for a product category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_category": {
                        "type": "string",
                        "description": "Product category: electronics, clothing, furniture, etc.",
                    }
                },
                "required": ["product_category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_faq",
            "description": "Search the FAQ knowledge base to answer a common customer question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or question to search for"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_ticket",
            "description": "Escalate a customer issue to a human support agent.",
            "parameters": {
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
        },
    },
]

MOCK_TOOL_RESULTS = {
    "lookup_order": lambda a: (
        f"Order {a.get('order_id', 'unknown')}: Status=In Transit, "
        "Carrier=FedEx, Est. Delivery=Tomorrow by 5pm."
    ),
    "check_refund_policy": lambda a: (
        f"Return policy for {a.get('product_category', 'items')}: "
        "30-day returns with receipt. Electronics require original packaging. "
        "Clothing must have tags attached."
    ),
    "search_faq": lambda a: (
        f"FAQ — '{a.get('query', '')}': "
        "Store hours Mon-Sat 9am-9pm, Sun 10am-6pm. "
        "Standard shipping 5-7 business days. "
        "International shipping available to 40+ countries."
    ),
    "escalate_ticket": lambda a: (
        f"Ticket escalated. Priority={a.get('priority', 'medium')}. "
        f"Reason: {a.get('reason', 'unspecified')}. "
        "Agent will contact customer within 1 business day."
    ),
}

SYSTEM_PROMPT = (
    "You are a helpful customer support agent. "
    "Always use the available tools to look up information before responding. "
    "Call the most appropriate tool(s) first, then give a clear answer based on the result."
)

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = ROOT / "data" / "scenarios.json"
OUTPUT_PATH = ROOT / "results" / "agent_traces.json"


def execute_tool(name: str, args: dict) -> str:
    handler = MOCK_TOOL_RESULTS.get(name)
    return handler(args) if handler else f"Unknown tool: {name}"


def run_agent(client: Groq, model: str, user_input: str) -> dict:
    """Run a single agentic turn: tool call(s) → final response."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    tool_calls_made = []

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}
                output = execute_tool(tc.function.name, args)
                tool_calls_made.append({
                    "name": tc.function.name,
                    "args": args,
                    "output": output,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                })
            # Second turn: generate final response using tool results
            resp2 = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=400,
            )
            final_output = resp2.choices[0].message.content or ""
        else:
            # Model responded without calling any tools
            final_output = msg.content or ""

    except Exception as e:
        # Model doesn't support tool calling — fall back to plain text
        try:
            fallback = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_input},
                ],
                temperature=0.0,
                max_tokens=400,
            )
            final_output = fallback.choices[0].message.content or ""
        except Exception as e2:
            final_output = f"[ERROR: {e2}]"

    return {"tool_calls": tool_calls_made, "final_output": final_output}


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")

    client = Groq(api_key=api_key)
    scenarios = json.loads(SCENARIOS_PATH.read_text())

    traces = []
    for scenario in scenarios:
        for tier, model in CHATBOTS.items():
            print(f"[s{scenario['id']}] {tier:<6} ({model}) ... ", end="", flush=True)
            result = run_agent(client, model, scenario["user_input"])
            tools_used = [t["name"] for t in result["tool_calls"]]
            print(f"tools={tools_used or 'none'}")
            traces.append({
                "id": scenario["id"],
                "tier": tier,
                "model": model,
                "user_input": scenario["user_input"],
                "expected_output": scenario["expected_output"],
                "expected_tools": scenario["expected_tools"],
                "tool_calls": result["tool_calls"],
                "final_output": result["final_output"],
            })
            time.sleep(0.5)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(traces, indent=2))
    print(f"\nWrote {len(traces)} agent traces to {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
