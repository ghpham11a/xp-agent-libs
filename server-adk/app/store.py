"""In-memory store for conversations and messages."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id() -> str:
    return uuid.uuid4().hex[:12]


# ── Storage ──────────────────────────────────────────────

_agents: dict[str, dict[str, Any]] = {
    "default": {
        "id": "default",
        "name": "Capital City Agent",
        "description": "A helpful agent that retrieves capital cities using the Google ADK.",
        "model": "gemini-2.5-flash",
        "system_prompt": "You are a helpful agent that provides the capital city of a country.",
        "config_json": None,
        "created_at": _now(),
        "updated_at": _now(),
    }
}

_conversations: dict[str, dict[str, Any]] = {}
_messages: dict[str, list[dict[str, Any]]] = {}  # conversation_id -> messages
_runs: dict[str, dict[str, Any]] = {}  # run_id -> run data


# ── Agents ───────────────────────────────────────────────

def list_agents() -> list[dict]:
    return list(_agents.values())


def get_agent(agent_id: str) -> dict | None:
    return _agents.get(agent_id)


# ── Conversations ────────────────────────────────────────

def list_conversations(agent_id: str | None = None) -> list[dict]:
    convs = list(_conversations.values())
    if agent_id:
        convs = [c for c in convs if c["agent_id"] == agent_id]
    return sorted(convs, key=lambda c: c["updated_at"], reverse=True)


def create_conversation(title: str, agent_id: str) -> dict:
    cid = _id()
    conv = {
        "id": cid,
        "agent_id": agent_id,
        "title": title,
        "created_at": _now(),
        "updated_at": _now(),
    }
    _conversations[cid] = conv
    _messages[cid] = []
    return conv


def get_conversation(conversation_id: str) -> dict | None:
    conv = _conversations.get(conversation_id)
    if conv is None:
        return None
    return {**conv, "messages": _messages.get(conversation_id, [])}


def delete_conversation(conversation_id: str) -> bool:
    if conversation_id in _conversations:
        del _conversations[conversation_id]
        _messages.pop(conversation_id, None)
        return True
    return False


# ── Messages ─────────────────────────────────────────────

def add_message(
    conversation_id: str,
    role: str,
    content: str,
    run_id: str | None = None,
    token_count: int | None = None,
    tool_calls: list | None = None,
) -> dict:
    msg = {
        "id": _id(),
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "run_id": run_id,
        "token_count": token_count,
        "tool_calls": tool_calls,
        "created_at": _now(),
    }
    _messages.setdefault(conversation_id, []).append(msg)
    # Update conversation timestamp
    if conversation_id in _conversations:
        _conversations[conversation_id]["updated_at"] = _now()
    return msg


# ── Runs ─────────────────────────────────────────────────

def create_run(conversation_id: str) -> str:
    run_id = _id()
    _runs[run_id] = {
        "id": run_id,
        "conversation_id": conversation_id,
        "plan": None,
        "files": [],
    }
    return run_id


def get_run(run_id: str) -> dict | None:
    return _runs.get(run_id)


def set_run_plan(run_id: str, plan: dict) -> None:
    if run_id in _runs:
        _runs[run_id]["plan"] = plan
