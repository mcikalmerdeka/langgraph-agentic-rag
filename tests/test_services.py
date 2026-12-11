"""Cached service and index lifecycle tests."""

from __future__ import annotations

from agentic_rag import services
from agentic_rag.store import IndexMeta


def _meta(source_hash: str = "same") -> IndexMeta:
    return IndexMeta(
        built_at="now",
        document_count=8,
        chunk_count=67,
        embedding_model="text-embedding-3-small",
        chunk_size=900,
        chunk_overlap=150,
        source_hash=source_hash,
    )


def test_ephemeral_store_uses_ephemeral_client(monkeypatch):
    sentinel = object()
    captured = {}

    class FakeStore:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("RAG_INDEX_MODE", "ephemeral")
    monkeypatch.setattr(services, "KnowledgeStore", FakeStore)
    monkeypatch.setattr(services.chromadb, "EphemeralClient", lambda: sentinel)
    services.clear_caches()
    try:
        services.get_store()
        assert captured["client"] is sentinel
    finally:
        services.clear_caches()


def test_ephemeral_index_builds_once(monkeypatch):
    state = object()
    calls = {"count": 0}

    def fake_build(progress=None):
        calls["count"] += 1
        return state

    monkeypatch.setenv("RAG_INDEX_MODE", "ephemeral")
    monkeypatch.setattr(services, "_build_index", fake_build)
    services.clear_caches()
    try:
        first = services.get_index_state()
        second = services.get_index_state()
        assert first is state
        assert second is state
        assert calls["count"] == 1
    finally:
        services.clear_caches()


def test_ephemeral_index_is_never_stale(monkeypatch):
    monkeypatch.setenv("RAG_INDEX_MODE", "ephemeral")
    assert services.index_is_stale(_meta("old"), source_hash_fn=lambda: "new") is False


def test_malformed_index_metadata_is_treated_as_not_built(monkeypatch):
    def broken_meta():
        raise ValueError("Malformed index metadata")

    monkeypatch.setattr(services, "load_index_meta", broken_meta)
    services.clear_caches()
    try:
        assert services.get_index_state() is None
    finally:
        services.clear_caches()


def test_index_is_stale_when_source_hash_differs():
    assert services.index_is_stale(_meta("old"), source_hash_fn=lambda: "new") is True


def test_index_is_fresh_when_hash_and_settings_match():
    assert services.index_is_stale(_meta("same"), source_hash_fn=lambda: "same") is False


def test_index_is_stale_when_embedding_model_changes(monkeypatch):
    monkeypatch.setattr(services, "EMBEDDING_MODEL", "different-model")
    assert services.index_is_stale(_meta("same"), source_hash_fn=lambda: "same") is True
