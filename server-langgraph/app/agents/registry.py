"""Agent registry: maps agent_id -> builder function -> cached compiled graph."""

from __future__ import annotations

from typing import Callable, Any


class AgentRegistry:
    _builders: dict[str, Callable[[], Any]] = {}
    _graphs: dict[str, Any] = {}

    @classmethod
    def register(cls, agent_id: str):
        def wrapper(fn: Callable[[], Any]):
            cls._builders[agent_id] = fn
            return fn
        return wrapper

    @classmethod
    def get_graph(cls, agent_id: str):
        if agent_id not in cls._graphs:
            builder = cls._builders.get(agent_id)
            if builder is None:
                raise KeyError(f"Unknown agent_id: {agent_id!r}")
            cls._graphs[agent_id] = builder()
        return cls._graphs[agent_id]

    @classmethod
    def list_ids(cls) -> list[str]:
        return list(cls._builders.keys())
