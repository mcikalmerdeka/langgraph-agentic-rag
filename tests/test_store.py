"""Persistent Chroma store and index metadata tests."""

from __future__ import annotations

import json

import chromadb
import pytest

from agentic_rag.documents import Chunk
from agentic_rag.store import (
    IndexMeta,
    KnowledgeStore,
    load_index_meta,
    save_index_meta,
)


def _store(name: str) -> KnowledgeStore:
    return KnowledgeStore(
        client=chromadb.EphemeralClient(),
        collection_name=name,
    )


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id="a",
            text="alpha",
            metadata={"doc_id": "d", "chunk_id": "a", "nested": {"x": 1}},
        ),
        Chunk(
            id="b",
            text="beta",
            metadata={"doc_id": "d", "chunk_id": "b", "page": 2},
        ),
    ]


def test_store_add_query_and_reset():
    store = _store("test_store_add_query")
    store.reset()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    assert store.count() == 2
    hits = store.query([1.0, 0.0], 1)
    assert hits[0][0].id == "a"
    assert hits[0][1] > 0.9

    store.reset()
    assert store.count() == 0


def test_store_all_chunks_round_trips_metadata():
    store = _store("test_store_all_chunks")
    store.reset()
    store.add(_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    chunks = store.all_chunks()
    assert [chunk.id for chunk in chunks] == ["a", "b"]
    assert chunks[0].metadata["nested"] == "{'x': 1}"
    assert chunks[1].metadata["page"] == 2


def test_store_rejects_embedding_count_mismatch():
    store = _store("test_store_mismatch")
    store.reset()
    with pytest.raises(ValueError, match="matching"):
        store.add(_chunks(), [[1.0, 0.0]])


def test_index_meta_round_trip(tmp_path):
    meta = IndexMeta(
        built_at="2026-12-10T00:00:00+00:00",
        document_count=8,
        chunk_count=67,
        embedding_model="text-embedding-3-small",
        chunk_size=900,
        chunk_overlap=150,
        source_hash="abc",
    )
    path = tmp_path / "index_meta.json"
    save_index_meta(meta, path)
    assert load_index_meta(path) == meta


def test_load_index_meta_missing_returns_none(tmp_path):
    assert load_index_meta(tmp_path / "missing.json") is None


def test_load_index_meta_malformed_raises(tmp_path):
    path = tmp_path / "index_meta.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        load_index_meta(path)


def test_index_meta_json_is_human_readable(tmp_path):
    meta = IndexMeta("now", 1, 2, "m", 900, 150, "hash")
    path = tmp_path / "index_meta.json"
    save_index_meta(meta, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["chunk_count"] == 2
