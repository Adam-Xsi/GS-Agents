"""The plan - act - observe loop."""

from __future__ import annotations

from dataclasses import dataclass, field

from .memory import ShortTermMemory
from .models import Model, ModelError
from .planner import FinalAnswer, ToolCall, parse_plan, parse_step, plan_messages, step_messages, ParseError
from .tools import ToolError, ToolRegistry
from .trace import Trace


@dataclass
class AgentResult:
    """Outcome of one run."""

    answer: str | None
    status: str  # "answered", "max_steps", "model_error" or "parse_error"
    steps: int
    plan: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


class Agent:
    """Minimal agent: plan once, then act and observe until it answers."""

    def __init__(
        self,
        model: Model,
        tools: ToolRegistry,
        max_steps: int = 6,
        trace: Trace | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.trace = trace if trace is not None else Trace(console=False)
        self.memory = ShortTermMemory()

    def _make_plan(self, goal: str) -> list[str]:
        reply = self.model.complete(plan_messages(goal, self.tools.describe()))
        try:
            return parse_plan(reply)
        except ParseError:
            # A missing plan is not fatal: the loop can still work step by step.
            return []

    def run(self, goal: str) -> AgentResult:
        self.memory.reset(goal)
        self.trace.record("goal", goal=goal, model=getattr(self.model, "name", type(self.model).__name__))

        try:
            plan = self._make_plan(goal)
        except ModelError as exc:
            self.trace.record("stop", reason=f"model error: {exc}")
            return self._result(None, "model_error", 0)
        self.memory.set_plan(plan)
        self.trace.record("plan", steps=plan)

        feedback: str | None = None
        parse_failures = 0
        for number in range(1, self.max_steps + 1):
            try:
                reply = self.model.complete(step_messages(self.memory.render(), self.tools.describe(), feedback))
            except ModelError as exc:
                self.trace.record("stop", reason=f"model error: {exc}")
                return self._result(None, "model_error", number - 1)
            feedback = None

            try:
                decision = parse_step(reply)
            except ParseError as exc:
                parse_failures += 1
                message = f"could not parse model reply: {exc}"
                self.trace.record("error", step=number, text=message)
                self.memory.add_step("", "invalid reply", message)
                if parse_failures >= 2:
                    self.trace.record("stop", reason="two replies in a row could not be parsed")
                    return self._result(None, "parse_error", number)
                feedback = 'Your last reply was not valid JSON in the required format. Reply with one JSON object.'
                continue
            parse_failures = 0

            if isinstance(decision, FinalAnswer):
                if decision.thought:
                    self.trace.record("thought", step=number, text=decision.thought)
                self.trace.record("answer", text=decision.answer, step=number)
                return self._result(decision.answer, "answered", number)

            assert isinstance(decision, ToolCall)
            if decision.thought:
                self.trace.record("thought", step=number, text=decision.thought)
            self.trace.record("action", step=number, tool=decision.tool, args=decision.args)
            try:
                observation = self.tools.call(decision.tool, decision.args)
            except ToolError as exc:
                observation = f"Error: {exc}"
                self.trace.record("error", step=number, text=str(exc))
            else:
                self.trace.record("observation", step=number, text=observation)
            args_text = ", ".join(f"{k}={v!r}" for k, v in decision.args.items())
            self.memory.add_step(decision.thought, f"{decision.tool}({args_text})", observation)

        self.trace.record("stop", reason=f"reached max_steps={self.max_steps} without an answer")
        return self._result(None, "max_steps", self.max_steps)

    def _result(self, answer: str | None, status: str, steps: int) -> AgentResult:
        return AgentResult(
            answer=answer,
            status=status,
            steps=steps,
            plan=list(self.memory.plan),
            trace=list(self.trace.events),
        )
