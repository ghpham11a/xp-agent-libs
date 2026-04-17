"""Agent registry — import agent modules here to trigger registration."""

from .registry import AgentRegistry
from . import capital_agent  # noqa: F401 — triggers @register

get_graph = AgentRegistry.get_graph
