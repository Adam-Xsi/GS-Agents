"""Short-term memory for a single agent run.

The memory keeps the goal, the plan and every action with its observation.
It is rendered as text and sent back to the model on each step, which is how
the model sees what it already tried. Nothing is kept between runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    """One action and the observation it produced."""

    number: int
    thought: str
    action: str
    observation: str


@dataclass
class ShortTermMemory:
    """Goal, plan and steps of the current run."""

    goal: str = ""
    plan: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)

    def reset(self, goal: str) -> None:
        self.goal = goal
        self.plan = []
        self.steps = []

    def set_plan(self, plan: list[str]) -> None:
        self.plan = list(plan)

    def add_step(self, thought: str, action: str, observation: str) -> Step:
        step = Step(len(self.steps) + 1, thought, action, observation)
        self.steps.append(step)
        return step

    def render(self) -> str:
        """Return the memory as plain text for the model prompt."""
        lines = [f"Goal: {self.goal}"]
        if self.plan:
            lines.append("Plan:")
            lines.extend(f"  {i}. {item}" for i, item in enumerate(self.plan, 1))
        if self.steps:
            lines.append("Steps so far:")
            for step in self.steps:
                if step.thought:
                    lines.append(f"  Step {step.number} thought: {step.thought}")
                lines.append(f"  Step {step.number} action: {step.action}")
                lines.append(f"  Step {step.number} observation: {step.observation}")
        return "\n".join(lines)
