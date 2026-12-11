"""Hybrid retrieval, BM25, RRF, and reranker tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agentic_rag.documents import Chunk
from agentic_rag.retrieval import (
    BM25Index,
    IndexState,
    RetrievalConfig,
    candidate_count,
    reciprocal_rank_fusion,
    retrieve,
    tokenize,
)
from agentic_rag.store import IndexMeta


def _meta() -> IndexMeta:
    return IndexMeta("now", 1, 2, "text-embedding-3-small", 900, 150, "hash")


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id="a",
            text="recharge leave expires in December",
            metadata={"chunk_id": "a", "title": "Handbook", "section": "Time off"},
        ),
        Chunk(
            id="b",
            text="atlas connector pricing and limits",
            metadata={"chunk_id": "b", "title": "Atlas", "section": "Pricing"},
        ),
        Chunk(
            id="c",
            text="beacon incident escalation steps",
            metadata={"chunk_id": "c", "title": "Beacon", "section": "Escalation"},
        ),
    ]


def _index() -> IndexState:
    chunks = _chunks()
    return IndexState(chunks=chunks, bm25=BM25Index(chunks), meta=_meta())


class FakeStore:
    def __init__(self, results):
        self.results = results

    def query(self, query_embedding, k):
        return self.results[:k]


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Recharge leave, expires Dec 31!") == [
        "recharge",
        "leave",
        "expires",
        "dec",
        "31",
    ]


def test_bm25_ranks_keyword_match_first():
    chunks = _chunks()
    index = BM25Index(chunks)
    results = index.search("recharge leave", 1)
    assert results[0][0] == 0


def test_rrf_fuses_rankings():
    scores = reciprocal_rank_fusion([[1, 2], [2, 1]], rrf_k=60)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_candidate_count_caps_at_total():
    assert candidate_count(6, 10) == 10
    assert candidate_count(6, 100) == 24
    assert candidate_count(6, 0) == 0


def test_retrieve_hybrid_returns_fused_hits():
    chunks = _chunks()
    store = FakeStore([(chunks[1], 0.9), (chunks[0], 0.8)])
    result = retrieve(
        "recharge leave",
        [1.0, 0.0],
        store,
        _index(),
        RetrievalConfig(mode="Hybrid", rerank=False),
    )

    assert {hit.chunk.id for hit in result.hits} == {"a", "b"}
    assert result.hits[0].fused_score > 0
    assert result.reranked is False


def test_retrieve_dense_uses_only_dense_results():
    chunks = _chunks()
    store = FakeStore([(chunks[2], 0.95)])
    result = retrieve(
        "anything",
        [1.0, 0.0],
        store,
        _index(),
        RetrievalConfig(mode="Dense", rerank=False),
    )

    assert [hit.chunk.id for hit in result.hits] == ["c"]
    assert result.hits[0].dense_rank == 1


def test_retrieve_falls_back_when_reranker_fails():
    chunks = _chunks()
    store = FakeStore([(chunks[0], 0.9), (chunks[1], 0.8)])

    class BrokenReranker:
        def rerank(self, query, hits, top_k):
            raise RuntimeError("model download failed")

    result = retrieve(
        "recharge leave",
        [1.0, 0.0],
        store,
        _index(),
        RetrievalConfig(mode="Dense", rerank=True),
        reranker=BrokenReranker(),
    )

    assert result.hits
    assert any("Reranker unavailable" in note for note in result.notes)


def test_retrieve_applies_successful_reranker():
    chunks = _chunks()
    store = FakeStore([(chunks[0], 0.9), (chunks[1], 0.8)])

    class ReverseReranker:
        def rerank(self, query, hits, top_k):
            return [
                replace(hit, rerank_score=1.0 - index * 0.1)
                for index, hit in enumerate(reversed(hits))
            ][:top_k]

    result = retrieve(
        "recharge leave",
        [1.0, 0.0],
        store,
        _index(),
        RetrievalConfig(mode="Dense", rerank=True),
        reranker=ReverseReranker(),
    )

    assert result.reranked is True
    assert result.hits[0].chunk.id == "b"
    assert result.hits[0].rerank_score == 1.0
