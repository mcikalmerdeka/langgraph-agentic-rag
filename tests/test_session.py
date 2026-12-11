"""Session-state defaults and chat-session tests."""

from __future__ import annotations

from agentic_rag.session import (
    ACTIVE_CHAT,
    CHATS,
    EFFORT,
    RERANK,
    RETRIEVAL_MODE,
    init_state,
)
from tests.fakes import fake_chat_record


def test_init_state_sets_defaults_and_one_chat():
    state = {}
    init_state(state)
    assert state[EFFORT] == "Low"
    assert state[RETRIEVAL_MODE] == "Hybrid"
    assert state[RERANK] is True
    assert len(state[CHATS]) == 1
    assert state[ACTIVE_CHAT] in state[CHATS]


def test_init_state_does_not_overwrite_existing_values():
    state = {EFFORT: "High"}
    init_state(state)
    assert state[EFFORT] == "High"


def test_chats_are_not_shared_between_states():
    first = {}
    second = {}
    init_state(first)
    init_state(second)
    first[CHATS]["extra"] = fake_chat_record("extra")
    assert "extra" not in second[CHATS]


def test_init_state_selects_latest_chat_when_active_is_missing():
    older = fake_chat_record("older", updated_at="2026-12-10T10:00:00+00:00")
    newer = fake_chat_record("newer", updated_at="2026-12-10T12:00:00+00:00")
    state = {CHATS: {"older": older, "newer": newer}, ACTIVE_CHAT: "missing"}

    init_state(state)

    assert state[ACTIVE_CHAT] == "newer"
