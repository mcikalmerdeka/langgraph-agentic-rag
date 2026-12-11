"""Streamlit session-state keys, chat sessions, defaults, and reset helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, MutableMapping
from uuid import uuid4

import streamlit as st

from .config import (
    DEFAULT_MAX_WEB_RESULTS,
    DEFAULT_RERANK,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
)
from .models import DEFAULT_EFFORT

CHATS = "chats"
ACTIVE_CHAT = "active_chat"
EFFORT = "effort"
RETRIEVAL_MODE = "retrieval_mode"
RERANK = "rerank_enabled"
TOP_K = "top_k"
WEB_ENABLED = "web_enabled"
MAX_WEB_RESULTS = "max_web_results"
PENDING_QUESTION = "pending_question"
PLAYGROUND_RESULT = "playground_result"

DEFAULT_STATE: dict[str, Any] = {
    EFFORT: DEFAULT_EFFORT,
    RETRIEVAL_MODE: DEFAULT_RETRIEVAL_MODE,
    RERANK: DEFAULT_RERANK,
    TOP_K: DEFAULT_TOP_K,
    WEB_ENABLED: True,
    MAX_WEB_RESULTS: DEFAULT_MAX_WEB_RESULTS,
    PENDING_QUESTION: None,
    PLAYGROUND_RESULT: None,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_chat(title: str = "New chat") -> dict[str, Any]:
    timestamp = _now()
    return {
        "id": uuid4().hex,
        "title": title,
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
        "traces": [],
        "selected_trace": None,
    }


def init_state(state: MutableMapping[str, Any]) -> None:
    """Apply defaults and ensure at least one active chat exists."""
    for key, value in DEFAULT_STATE.items():
        state.setdefault(key, value)

    chats = state.setdefault(CHATS, {})
    if not chats:
        chat = _new_chat()
        chats[chat["id"]] = chat
        state[ACTIVE_CHAT] = chat["id"]
    elif state.get(ACTIVE_CHAT) not in chats:
        state[ACTIVE_CHAT] = max(
            chats.values(), key=lambda chat: chat["updated_at"]
        )["id"]


def init_session_state() -> None:
    """Apply defaults to Streamlit's session state."""
    init_state(st.session_state)


def _chats() -> dict[str, dict[str, Any]]:
    return st.session_state.setdefault(CHATS, {})


def get_active_chat() -> dict[str, Any]:
    """Return the active chat, creating or repairing it when needed."""
    chats = _chats()
    active = st.session_state.get(ACTIVE_CHAT)
    if active not in chats:
        if not chats:
            chat = _new_chat()
            chats[chat["id"]] = chat
            active = chat["id"]
        else:
            active = max(
                chats.values(), key=lambda chat: chat["updated_at"]
            )["id"]
        st.session_state[ACTIVE_CHAT] = active
    return chats[active]


def active_chat_id() -> str:
    return get_active_chat()["id"]


def get_messages() -> list[dict[str, Any]]:
    return get_active_chat()["messages"]


def set_messages(messages: list[dict[str, Any]]) -> None:
    chat = get_active_chat()
    chat["messages"] = list(messages)
    touch_chat()


def get_traces() -> list[dict[str, Any]]:
    return get_active_chat()["traces"]


def add_trace(record: dict[str, Any]) -> None:
    chat = get_active_chat()
    chat["traces"] = [*chat["traces"], record]
    touch_chat()


def get_trace(trace_id: str | None) -> dict[str, Any] | None:
    if not trace_id:
        return None
    for record in get_traces():
        if record.get("id") == trace_id:
            return record
    return None


def get_selected_trace() -> str | None:
    return get_active_chat().get("selected_trace")


def set_selected_trace(trace_id: str) -> None:
    get_active_chat()["selected_trace"] = trace_id


def list_chats() -> list[dict[str, Any]]:
    """Return chats newest-first."""
    return sorted(
        _chats().values(),
        key=lambda chat: chat["updated_at"],
        reverse=True,
    )


def new_chat() -> str:
    """Create and select an empty chat."""
    chat = _new_chat()
    _chats()[chat["id"]] = chat
    st.session_state[ACTIVE_CHAT] = chat["id"]
    return chat["id"]


def select_chat(chat_id: str) -> None:
    if chat_id in _chats():
        st.session_state[ACTIVE_CHAT] = chat_id


def delete_chat(chat_id: str) -> None:
    """Delete a chat, selecting the newest remaining one or creating a fresh one."""
    chats = _chats()
    chats.pop(chat_id, None)
    if not chats:
        new_chat()
        return
    if st.session_state.get(ACTIVE_CHAT) == chat_id:
        st.session_state[ACTIVE_CHAT] = max(
            chats.values(), key=lambda chat: chat["updated_at"]
        )["id"]


def chat_title(chat: dict[str, Any]) -> str:
    return str(chat.get("title") or "New chat")


def touch_chat() -> None:
    """Update timestamps and derive the title from the first user message."""
    chat = get_active_chat()
    chat["updated_at"] = _now()
    if chat.get("title", "New chat") != "New chat":
        return
    for message in chat.get("messages", []):
        if message.get("role") != "user":
            continue
        content = " ".join(str(message.get("content", "")).split())
        if content:
            chat["title"] = content[:48] + ("…" if len(content) > 48 else "")
            return


def reset_session() -> None:
    """Clear all chats and settings, then create one fresh chat."""
    st.session_state.clear()
    init_session_state()


def set_pending_question(question: str) -> None:
    st.session_state[PENDING_QUESTION] = question


def pop_pending_question() -> str | None:
    return st.session_state.pop(PENDING_QUESTION, None)
