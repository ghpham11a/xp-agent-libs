import json
import logging
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agents import get_graph
from db.database import get_db
from db import queries

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations")

# Map conversation_id -> list of prior LangChain messages (in-memory history)
_conv_history: dict[str, list] = {}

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
    _conv_history.pop(conversation_id, None)
    return {"status": "ok"}


@router.post("/{conversation_id}/messages")
async def send_message(conversation_id: str, body: SendMessageBody):
    db = get_db()
    try:
        conv = queries.get_conversation(db, conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found")

        run_id = uuid.uuid4().hex[:12]
        queries.add_message(db, conversation_id, "user", body.content)
    finally:
        db.close()

    agent_id = conv.get("agent_id", "default")
    try:
        graph = get_graph(agent_id)
    except KeyError:
        raise HTTPException(404, f"Agent {agent_id!r} not found")

    return StreamingResponse(
        _stream_agent(graph, conversation_id, body.content, run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


async def _stream_agent(
    graph,
    conversation_id: str,
    user_content: str,
    run_id: str,
) -> AsyncGenerator[str, None]:
    """Run the LangGraph agent and yield SSE events matching the UI contract."""
    try:
        history = _conv_history.setdefault(conversation_id, [])
        user_msg = HumanMessage(content=user_content)
        input_messages = history + [user_msg]

        full_text = ""
        tool_calls: list[dict] = []
        # Map langgraph run_id (tool invocation id) -> index in tool_calls
        tool_call_index: dict[str, int] = {}
        final_messages = None

        async for event in graph.astream_events(
            {"messages": input_messages},
            version="v2",
        ):
            kind = event["event"]

            # Stream LLM token deltas
            if kind == "on_chat_model_stream":
                chunk = event["data"].get("chunk")
                if chunk is None:
                    continue
                text = getattr(chunk, "content", "") or ""
                # content may be a list of parts (Gemini)
                if isinstance(text, list):
                    text = "".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in text
                    )
                if text:
                    yield _sse({
                        "type": "text_delta",
                        "data": {"content": text},
                    })

            # Tool invocation started
            elif kind == "on_tool_start":
                tool_name = event.get("name", "")
                tool_input = event["data"].get("input") or {}
                # langchain wraps single-arg tools as {"input": {...}}
                if isinstance(tool_input, dict) and set(tool_input.keys()) == {"input"}:
                    tool_input = tool_input["input"]
                tc = {
                    "tool": tool_name,
                    "input": tool_input if isinstance(tool_input, dict) else {"input": tool_input},
                    "result": "",
                }
                tool_call_index[event["run_id"]] = len(tool_calls)
                tool_calls.append(tc)
                yield _sse({"type": "tool_call", "data": tc})

            # Tool invocation finished
            elif kind == "on_tool_end":
                idx = tool_call_index.get(event["run_id"])
                if idx is None:
                    continue
                output = event["data"].get("output")
                result_str = ""
                if output is not None:
                    content = getattr(output, "content", output)
                    result_str = content if isinstance(content, str) else json.dumps(content, default=str)
                tool_calls[idx]["result"] = result_str
                yield _sse({"type": "tool_result", "data": tool_calls[idx]})

            # Capture final state to extract the final assistant text
            elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                output = event["data"].get("output") or {}
                if isinstance(output, dict) and "messages" in output:
                    final_messages = output["messages"]

        # Extract final assistant text from final messages
        if final_messages:
            for m in reversed(final_messages):
                content = getattr(m, "content", None)
                if content and getattr(m, "type", None) == "ai":
                    if isinstance(content, list):
                        full_text = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p)
                            for p in content
                        )
                    else:
                        full_text = content
                    break
            # Persist full history for next turn
            _conv_history[conversation_id] = list(final_messages)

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
