"""Configuration and secret lookup tests."""

from __future__ import annotations

from agentic_rag.config import (
    CHROMA_DIR,
    KB_DIR,
    PROJECT_ROOT,
    VECTOR_DIR,
    get_api_key,
    get_index_mode,
    get_secret,
)


def test_get_secret_prefers_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-value")
    assert get_secret("OPENAI_API_KEY") == "env-value"


def test_get_api_key_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_api_key("OPENAI_API_KEY") is None


def test_project_paths_live_under_root():
    assert KB_DIR.is_relative_to(PROJECT_ROOT)
    assert CHROMA_DIR.is_relative_to(VECTOR_DIR)


def test_index_mode_defaults_to_persistent(monkeypatch):
    monkeypatch.delenv("RAG_INDEX_MODE", raising=False)
    assert get_index_mode() == "persistent"


def test_index_mode_reads_environment(monkeypatch):
    monkeypatch.setenv("RAG_INDEX_MODE", "ephemeral")
    assert get_index_mode() == "ephemeral"


def test_index_mode_falls_back_for_unknown_value(monkeypatch):
    monkeypatch.setenv("RAG_INDEX_MODE", "surprise")
    assert get_index_mode() == "persistent"
