"""Tool registry and the built-in tools."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .calculator import CalculatorError, calculator, safe_eval
from .search_notes import NotesSearch, NotesSearchError

__all__ = [
    "CalculatorError",
    "NotesSearch",
    "NotesSearchError",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "calculator",
    "default_registry",
    "safe_eval",
]


class ToolError(ValueError):
    """Raised when a tool call is invalid. The message is shown to the model."""


@dataclass
class Tool:
    """A named callable with a description and named parameters."""

    name: str
    description: str
    parameters: dict[str, str]
    func: Callable[..., Any]
    required: list[str] = field(default_factory=list)

    def signature(self) -> str:
        params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"{self.name}({params}) - {self.description}"


class ToolRegistry:
    """Holds tools by name and runs validated calls."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def add(
        self,
        name: str,
        description: str,
        parameters: dict[str, str],
        required: list[str] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that registers a function as a tool."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            req = required if required is not None else list(parameters)
            self.register(Tool(name, description, parameters, func, req))
            return func

        return decorator

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        return "\n".join(f"- {tool.signature()}" for tool in self._tools.values())

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool and return its result as text.

        Raises ToolError for unknown tools, bad arguments or tool failures,
        so the agent can record the error as an observation.
        """
        if name not in self._tools:
            known = ", ".join(self._tools) or "none"
            raise ToolError(f"unknown tool '{name}'. Available tools: {known}")
        tool = self._tools[name]
        if not isinstance(args, dict):
            raise ToolError(f"arguments for '{name}' must be a JSON object")
        unknown = set(args) - set(tool.parameters)
        if unknown:
            raise ToolError(f"unknown argument(s) for '{name}': {', '.join(sorted(unknown))}")
        missing = [p for p in tool.required if p not in args]
        if missing:
            raise ToolError(f"missing argument(s) for '{name}': {', '.join(missing)}")
        try:
            inspect.signature(tool.func).bind(**args)
            result = tool.func(**args)
        except ToolError:
            raise
        except (CalculatorError, NotesSearchError, TypeError, ValueError) as exc:
            raise ToolError(f"{name} failed: {exc}") from exc
        return result if isinstance(result, str) else str(result)


def default_registry(notes_dir: str | Path) -> ToolRegistry:
    """Registry with the calculator and notes search tools."""
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression (+, -, *, /, //, %, **, parentheses, abs, round, min, max, sqrt).",
            parameters={"expression": "string"},
            func=calculator,
            required=["expression"],
        )
    )
    registry.register(
        Tool(
            name="search_notes",
            description="Search local Markdown notes by keywords and return the best matching sections.",
            parameters={"query": "string", "max_results": "integer, optional"},
            func=NotesSearch(notes_dir),
            required=["query"],
        )
    )
    return registry
