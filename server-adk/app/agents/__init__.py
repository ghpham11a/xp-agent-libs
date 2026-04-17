"""Agent registry — import agent modules here to trigger registration."""

from .registry import AgentRegistry, SESSION_SERVICE
from . import capital_agent  # noqa: F401 — triggers @register

get_runner = AgentRegistry.get_runner
