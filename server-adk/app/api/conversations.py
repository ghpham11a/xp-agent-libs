import json
import logging
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types
from pydantic import BaseModel

from agents import SESSION_SERVICE, get_runner
from db.database import get_db
from db import queries

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations")

# Map conversation_id -> ADK session_id / user_id
_conv_sessions: dict[str, dict] = {}

# ── Schemas ──────────────────────────────────────────────

class CreateConversationBody(BaseModel):
    title: str = "New conversation"
    agent_id: str = "default"


class SendMessageBody(BaseModel):
    content: str

# ── Routes ──────────────────────────────────────────────

@router.get("/")
def list_conversations(agent_id: str | None = None):
    db = get_db()
    try:
        return queries.list_conversations(db, agent_id)
    finally:
        db.close()


@router.post("/")
def create_conversation(body: CreateConversationBody):
    db = get_db()
    try:
        conv_id = queries.create_conversation(db, body.title, body.agent_id)
        return queries.get_conversation(db, conv_id)
    finally:
        db.close()


@router.get("/{conversation_id}")
def get_conversation(conversation_id: str):
    db = get_db()
    try:
        conv = queries.get_conversation(db, conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found")
        conv["messages"] = queries.get_messages(db, conversation_id)
        return conv
    finally:
        db.close()


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: str):
    db = get_db()
    try:
        conv = queries.get_conversation(db, conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found")
        queries.delete_conversation(db, conversation_id)
    finally:
        db.close()
    _conv_sessions.pop(conversation_id, None)
    return {"status": "ok"}


@router.post("/{conversation_id}/messages")
async def send_message(conversation_id: str, body: SendMessageBody):
    db = get_db()
    try:
        conv = queries.get_conversation(db, conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found")

        # Save user message
        run_id = uuid.uuid4().hex[:12]
        queries.add_message(db, conversation_id, "user", body.content)
    finally:
        db.close()

    # Resolve the runner for this conversation's agent
    agent_id = conv.get("agent_id", "default")
    try:
        runner = get_runner(agent_id)
    except KeyError:
        raise HTTPException(404, f"Agent {agent_id!r} not found")

    return StreamingResponse(
        _stream_agent(runner, conversation_id, body.content, run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


async def _stream_agent(
    runner,
    conversation_id: str,
    user_content: str,
    run_id: str,
) -> AsyncGenerator[str, None]:
    """Run the ADK agent and yield SSE events matching the UI contract."""
    try:
        # Get or create ADK session for this conversation
        sess_info = _conv_sessions.get(conversation_id)
        if sess_info is None:
            user_id = f"user_{conversation_id}"
            session = await SESSION_SERVICE.create_session(
                app_name="adk_chat",
                user_id=user_id,
            )
            sess_info = {"user_id": user_id, "session_id": session.id}
            _conv_sessions[conversation_id] = sess_info

        user_msg = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_content)],
        )

        run_config = RunConfig(streaming_mode=StreamingMode.SSE)

        full_text = ""
        tool_calls = []

        async for event in runner.run_async(
            user_id=sess_info["user_id"],
            session_id=sess_info["session_id"],
            new_message=user_msg,
            run_config=run_config,
        ):
            if not event.content or not event.content.parts:
                continue

            is_partial = getattr(event, "partial", False)

            for part in event.content.parts:
                # Stream thinking tokens in real-time (partial chunks only)
                if part.text and getattr(part, "thought", False):
                    if is_partial:
                        yield _sse({
                            "type": "thinking",
                            "data": {"content": part.text},
                        })
                    continue

                # Text: stream partial chunks as text_delta,
                # capture the final aggregated text for storage
                if part.text:
                    if is_partial:
                        yield _sse({
                            "type": "text_delta",
                            "data": {"content": part.text},
                        })
                    else:
                        full_text = part.text
                    continue

                # Stream tool calls in real-time
                if hasattr(part, "function_call") and part.function_call:
                    fc = part.function_call
                    tool_call = {
                        "tool": fc.name,
                        "input": dict(fc.args) if fc.args else {},
                        "result": "",
                    }
                    tool_calls.append(tool_call)
                    yield _sse({
                        "type": "tool_call",
                        "data": tool_call,
                    })
                    continue

                # Stream tool results in real-time
                if hasattr(part, "function_response") and part.function_response:
                    fr = part.function_response
                    result_str = json.dumps(fr.response) if fr.response else ""
                    for tc in reversed(tool_calls):
                        if tc["tool"] == fr.name and tc["result"] == "":
                            tc["result"] = result_str
                            yield _sse({
                                "type": "tool_result",
                                "data": tc,
                            })
                            break

        # Save assistant message to database
        db = get_db()
        try:
            queries.add_message(
                db,
                conversation_id,
                "assistant",
                full_text,
                run_id=run_id,
                tool_calls=tool_calls if tool_calls else None,
            )
        finally:
            db.close()

        # Done event
        yield _sse({
            "type": "done",
            "data": {
                "run_id": run_id,
                "iterations": 1,
                "total_tokens": 0,
                "final_text": full_text,
            },
        })

    except Exception as e:
        logger.exception("Agent streaming error")
        yield _sse({
            "type": "error",
            "data": {"message": str(e)},
        })
