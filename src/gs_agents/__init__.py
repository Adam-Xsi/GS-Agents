"""GS-Agents: a minimal agent that plans steps, uses tools and logs every step."""

from .agent import Agent, AgentResult
from .memory import ShortTermMemory
from .models import Model, ModelError, OpenAICompatibleModel, ScriptedModel, load_dotenv
from .tools import Tool, ToolError, ToolRegistry, default_registry
from .trace import Trace

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "Model",
    "ModelError",
    "OpenAICompatibleModel",
    "ScriptedModel",
    "ShortTermMemory",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "Trace",
    "load_dotenv",
]
