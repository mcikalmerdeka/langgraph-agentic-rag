"""Shared test doubles and small fixtures."""

from __future__ import annotations

from typing import Any

from agentic_rag.documents import Chunk


class FakeResponse:
    def __init__(self, content: str = "", usage: dict[str, Any] | None = None):
        self.content = content
        self.text = content
        self.usage_metadata = usage or {}


class FakeStructured:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result


class FakeModel:
    def __init__(self, text: str = "", structured=None):
        self.text = text
        self.structured = structured
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeResponse(self.text)

    def with_structured_output(self, schema):
        return FakeStructured(self.structured)


class BrokenModel:
    """A model whose structured and plain calls both fail."""

    def invoke(self, messages):
        raise RuntimeError("provider down")

    def with_structured_output(self, schema):
        class Broken:
            def invoke(self, messages):
                raise RuntimeError("provider down")

        return Broken()


class FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(index)] for index, _ in enumerate(texts)]


def handbook_chunk() -> Chunk:
    return Chunk(
        id="handbook:0:0",
        text="Recharge leave is 15 days per calendar year and expires on 31 December.",
        metadata={
            "chunk_id": "handbook:0:0",
            "doc_id": "handbook",
            "title": "Orrery Labs employee handbook",
            "filename": "00_company_handbook.md",
            "category": "People & policy",
            "section": "Time off",
            "chunk_index": 0,
            "total_chunks": 2,
            "source": "knowledge_base",
        },
    )


def atlas_chunk() -> Chunk:
    return Chunk(
        id="atlas:0:0",
        text="Atlas Starter includes 500,000 API calls and five connectors.",
        metadata={
            "chunk_id": "atlas:0:0",
            "doc_id": "atlas",
            "title": "Atlas platform guide",
            "filename": "01_atlas_platform.md",
            "category": "Product",
            "section": "Pricing",
            "chunk_index": 1,
            "total_chunks": 2,
            "source": "knowledge_base",
        },
    )


def two_chunks() -> list[Chunk]:
    return [handbook_chunk(), atlas_chunk()]


class FakeDenseStore:
    def __init__(self, hits):
        self.hits = hits

    def query(self, query_embedding, k):
        return self.hits[:k]


def fake_store() -> FakeDenseStore:
    return FakeDenseStore([(handbook_chunk(), 0.9), (atlas_chunk(), 0.8)])


def fake_index_state():
    from agentic_rag.config import load_manifest
    from agentic_rag.documents import compute_source_hash
    from agentic_rag.retrieval import BM25Index, IndexState
    from agentic_rag.store import IndexMeta

    chunks = two_chunks()
    return IndexState(
        chunks=chunks,
        bm25=BM25Index(chunks),
        meta=IndexMeta(
            "now",
            8,
            2,
            "text-embedding-3-small",
            900,
            150,
            compute_source_hash(load_manifest()),
        ),
    )


def hit(
    chunk_id: str = "a",
    similarity: float = 0.9,
    dense_rank: int | None = 1,
    lexical_rank: int | None = None,
    fused_score: float = 0.03,
    rerank_score: float | None = None,
):
    from dataclasses import replace

    from agentic_rag.retrieval import RetrievalHit

    chunk = replace(handbook_chunk(), id=chunk_id)
    return RetrievalHit(
        chunk=chunk,
        similarity=similarity,
        dense_rank=dense_rank,
        lexical_rank=lexical_rank,
        fused_score=fused_score,
        rerank_score=rerank_score,
    )


def fake_trace_record(
    trace_id: str = "trace-1",
    question: str = "How many recharge days do employees get?",
    answer: str = "15 days, expiring on 31 December. [K1]",
    route: str = "knowledge_base",
    grounded: bool | None = True,
    useful: bool | None = True,
    created_at: str = "2026-12-10T12:00:00+00:00",
) -> dict:
    from agentic_rag.trace import RunSummary, step_event

    steps = [
        step_event(
            "route",
            "route",
            "complete",
            f"Route: {route.replace('_', ' ')}",
            detail="internal policy question",
            data={"route": route, "reason": "internal policy question"},
        ),
        step_event(
            "retrieve-0",
            "retrieve",
            "complete",
            "6 chunks · Hybrid",
            data={
                "hits": [
                    {
                        "chunk_id": "handbook:0:0",
                        "title": "Orrery Labs employee handbook",
                        "section": "Time off",
                        "similarity": 0.9,
                        "dense_rank": 1,
                        "lexical_rank": 1,
                        "fused_score": 0.032,
                        "rerank_score": 0.8,
                        "preview": "Recharge leave is 15 days.",
                        "text": "Recharge leave is 15 days per calendar year and expires on 31 December.",
                    }
                ],
                "notes": [],
            },
        ),
        step_event(
            "grade-0",
            "grade",
            "complete",
            "1/6 chunks relevant",
            detail="one relevant chunk",
            data={
                "verdicts": [
                    {
                        "index": 1,
                        "title": "Orrery Labs employee handbook",
                        "section": "Time off",
                        "relevant": True,
                        "preview": "Recharge leave is 15 days.",
                    }
                ],
                "reason": "one relevant chunk",
            },
        ),
        step_event(
            "generate-1",
            "generate",
            "complete",
            "Answer ready · 450 tokens",
            data={
                "tokens": {
                    "prompt_tokens": 300,
                    "completion_tokens": 150,
                    "total_tokens": 450,
                },
                "sources": [{"label": "K1", "title": "Handbook", "location": "Time off"}],
            },
        ),
        step_event(
            "verify-1",
            "verify",
            "complete",
            "Grounded: True · Useful: True",
            detail="supported by the handbook",
            data={"reason": "supported by the handbook"},
        ),
    ]
    trace = RunSummary(
        steps=steps,
        route=route,
        route_reason="internal policy question",
        loops=0,
        elapsed_ms=1200,
        web_used=False,
        grounded=grounded,
        useful=useful,
        verification_reason="supported by the handbook",
        standalone_question=None,
    )
    return {
        "id": trace_id,
        "question": question,
        "standalone_question": None,
        "answer": answer,
        "sources": [
            {
                "label": "K1",
                "kind": "knowledge_base",
                "title": "Orrery Labs employee handbook",
                "location": "Time off",
                "url": None,
                "snippet": "Recharge leave is 15 days.",
                "text": "Recharge leave is 15 days per calendar year.",
            }
        ],
        "trace": trace,
        "created_at": created_at,
    }

def fake_chat_record(
    chat_id: str = "chat-1",
    title: str = "New chat",
    messages: list | None = None,
    traces: list | None = None,
    selected_trace: str | None = None,
    updated_at: str = "2026-12-10T12:00:00+00:00",
) -> dict:
    return {
        "id": chat_id,
        "title": title,
        "created_at": "2026-12-10T12:00:00+00:00",
        "updated_at": updated_at,
        "messages": list(messages or []),
        "traces": list(traces or []),
        "selected_trace": selected_trace,
    }
