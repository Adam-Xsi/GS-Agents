"""Run the agent on one task.

By default the example runs offline with a scripted model, so it needs no API
key and always prints the same trace. Pass --live to use an OpenAI-compatible
endpoint configured in .env instead.

    python examples/basic_task.py
    python examples/basic_task.py --live
    python examples/basic_task.py --trace traces/basic_task.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gs_agents import Agent, ModelError, OpenAICompatibleModel, ScriptedModel, Trace, default_registry  # noqa: E402

NOTES_DIR = Path(__file__).resolve().parent / "notes"

GOAL = (
    "A lot holds 25 wafers. How many wafers are in 3 lots, "
    "and why do lithography bays use yellow light?"
)

# Replies the scripted model returns, in order: one plan, then one reply per step.
SCRIPTED_REPLIES = [
    json.dumps(
        {
            "plan": [
                "Calculate 3 * 25 with the calculator.",
                "Search the notes for why lithography uses yellow light.",
                "Combine both results into the answer.",
            ]
        }
    ),
    json.dumps(
        {
            "thought": "The wafer count is arithmetic, so I use the calculator.",
            "action": {"tool": "calculator", "args": {"expression": "3 * 25"}},
        }
    ),
    json.dumps(
        {
            "thought": "The reason for yellow light should be in the notes.",
            "action": {"tool": "search_notes", "args": {"query": "lithography yellow light"}},
        }
    ),
    json.dumps(
        {
            "thought": "I have the wafer count and the explanation from the notes.",
            "answer": (
                "3 lots hold 75 wafers. Lithography bays use yellow light because "
                "photoresist is sensitive to ultraviolet and blue light, and yellow "
                "light has those wavelengths filtered out."
            ),
        }
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the GS-Agents example task.")
    parser.add_argument("--live", action="store_true", help="use the model configured in .env")
    parser.add_argument("--goal", default=GOAL, help="task for the agent")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--trace", type=Path, default=None, help="write the trace to this JSONL file")
    args = parser.parse_args()

    if args.live:
        try:
            model = OpenAICompatibleModel.from_env(ROOT / ".env")
        except ModelError as exc:
            print(f"Cannot start live mode: {exc}. See .env.example.", file=sys.stderr)
            return 2
        goal = args.goal
    else:
        if args.goal != GOAL:
            print("A custom --goal needs --live; the offline script only answers the default goal.", file=sys.stderr)
            return 2
        model = ScriptedModel(SCRIPTED_REPLIES)
        goal = GOAL

    trace = Trace(console=True, jsonl_path=args.trace)
    agent = Agent(model=model, tools=default_registry(NOTES_DIR), max_steps=args.max_steps, trace=trace)
    result = agent.run(goal)
    if args.trace:
        print(f"Trace written to {args.trace}")
    return 0 if result.status == "answered" else 1


if __name__ == "__main__":
    raise SystemExit(main())
