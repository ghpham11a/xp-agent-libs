"""Agent registry: maps agent_id -> builder function -> cached Runner."""

from __future__ import annotations

from typing import Callable

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

SESSION_SERVICE = InMemorySessionService()


class AgentRegistry:
    _builders: dict[str, Callable[[], LlmAgent]] = {}
    _runners: dict[str, Runner] = {}

    @classmethod
    def register(cls, agent_id: str):
        """Decorator to register an agent builder function."""
        def wrapper(fn: Callable[[], LlmAgent]):
            cls._builders[agent_id] = fn
            return fn
        return wrapper

    @classmethod
    def get_runner(cls, agent_id: str) -> Runner:
        if agent_id not in cls._runners:
            builder = cls._builders.get(agent_id)
            if builder is None:
                raise KeyError(f"Unknown agent_id: {agent_id!r}")
            agent = builder()
            cls._runners[agent_id] = Runner(
                agent=agent,
                app_name="adk_chat",
                session_service=SESSION_SERVICE,
            )
        return cls._runners[agent_id]

    @classmethod
    def list_ids(cls) -> list[str]:
        return list(cls._builders.keys())
