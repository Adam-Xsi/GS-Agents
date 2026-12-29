"""Step trace: a readable console log and a JSONL file.

Each event is one line on the console and one JSON object per line in the
JSONL file, so a run can be read by a person or loaded by a script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO


def _short(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class Trace:
    """Collects events and writes them to the console and optionally JSONL."""

    def __init__(
        self,
        console: bool = True,
        jsonl_path: str | Path | None = None,
        stream: TextIO | None = None,
    ) -> None:
        self.console = console
        self.stream = stream or sys.stdout
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.events: list[dict[str, Any]] = []
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self.jsonl_path.write_text("", encoding="utf-8")

    def record(self, kind: str, **data: Any) -> dict[str, Any]:
        event = {"kind": kind, **data}
        self.events.append(event)
        if self.jsonl_path:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        if self.console:
            for line in self.format_event(event):
                print(line, file=self.stream)
        return event

    @staticmethod
    def format_event(event: dict[str, Any]) -> list[str]:
        kind = event["kind"]
        if kind == "goal":
            return [f"Goal: {event['goal']}", f"Model: {event['model']}"]
        if kind == "plan":
            return ["Plan:"] + [f"  {i}. {s}" for i, s in enumerate(event["steps"], 1)]
        if kind == "thought":
            return [f"[step {event['step']}] Thought: {_short(event['text'])}"]
        if kind == "action":
            args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in event["args"].items())
            return [f"[step {event['step']}] Action: {event['tool']}({args})"]
        if kind == "observation":
            return [f"[step {event['step']}] Observation: {_short(event['text'])}"]
        if kind == "error":
            return [f"[step {event['step']}] Error: {_short(event['text'])}"]
        if kind == "answer":
            return [f"Answer: {event['text']}"]
        if kind == "stop":
            return [f"Stopped: {event['reason']}"]
        return [f"{kind}: {_short({k: v for k, v in event.items() if k != 'kind'})}"]

    def to_text(self) -> str:
        lines: list[str] = []
        for event in self.events:
            lines.extend(self.format_event(event))
        return "\n".join(lines)
