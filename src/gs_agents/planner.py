"""Prompts and parsing of model replies.

The model answers with one JSON object per call. The planning call returns
`{"plan": [...]}`. Each loop step returns either a tool call
`{"thought": "...", "action": {"tool": "...", "args": {...}}}` or a final
answer `{"thought": "...", "answer": "..."}`.

A text protocol is used instead of provider-specific function calling so the
same loop works with any chat model and with the offline scripted model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

PLAN_SYSTEM_PROMPT = """You are the planning module of an agent that solves a goal with tools.
Write a short plan of 2 to 5 steps. Do not solve the goal yet.
Reply with one JSON object and nothing else:
{"plan": ["first step", "second step"]}

Available tools:
{tools}"""

ACT_SYSTEM_PROMPT = """You are an agent that solves a goal by repeating: think, act with one tool, observe the result.
Follow the plan, but change it if an observation shows it was wrong.
Use a tool when the goal needs a calculation or information from the notes. Do not invent tool results.
When you have enough information, give the final answer.

Reply with one JSON object and nothing else, in one of these forms:
{"thought": "why this step", "action": {"tool": "tool_name", "args": {"argument": "value"}}}
{"thought": "why the goal is solved", "answer": "final answer"}

Available tools:
{tools}"""

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class ParseError(ValueError):
    """Raised when a model reply is not a valid plan, action or answer."""


@dataclass
class ToolCall:
    thought: str
    tool: str
    args: dict[str, Any]


@dataclass
class FinalAnswer:
    thought: str
    answer: str


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a reply, tolerating code fences and prose."""
    if not isinstance(text, str):
        raise ParseError("reply is not text")
    candidates = [text.strip()]
    fence = _FENCE.search(text)
    if fence:
        candidates.insert(0, fence.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise ParseError("reply does not contain a JSON object")


def parse_plan(text: str) -> list[str]:
    data = extract_json(text)
    plan = data.get("plan")
    if not isinstance(plan, list) or not plan or not all(isinstance(s, str) for s in plan):
        raise ParseError('plan reply must contain "plan": [list of strings]')
    return [s.strip() for s in plan if s.strip()]


def parse_step(text: str) -> ToolCall | FinalAnswer:
    data = extract_json(text)
    thought = data.get("thought", "")
    if not isinstance(thought, str):
        thought = str(thought)
    if "answer" in data:
        answer = data["answer"]
        if not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False)
        return FinalAnswer(thought=thought, answer=answer)
    action = data.get("action")
    if isinstance(action, dict) and isinstance(action.get("tool"), str):
        args = action.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ParseError('"args" must be a JSON object')
        return ToolCall(thought=thought, tool=action["tool"], args=args)
    raise ParseError('step reply must contain "action" with a "tool" or an "answer"')


def plan_messages(goal: str, tools_description: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": PLAN_SYSTEM_PROMPT.replace("{tools}", tools_description)},
        {"role": "user", "content": f"Goal: {goal}"},
    ]


def step_messages(memory_text: str, tools_description: str, feedback: str | None = None) -> list[dict[str, str]]:
    content = memory_text
    if feedback:
        content += f"\n\n{feedback}"
    content += "\n\nDecide the next step."
    return [
        {"role": "system", "content": ACT_SYSTEM_PROMPT.replace("{tools}", tools_description)},
        {"role": "user", "content": content},
    ]
