"""Retrieve, grade, rewrite, and web-search node tests."""

from __future__ import annotations

from agentic_rag import nodes
from agentic_rag.nodes import GradeBatch, RewrittenQuestion
from tests.fakes import (
    BrokenModel,
    FakeEmbeddings,
    FakeModel,
    fake_index_state,
    fake_store,
    two_chunks,
)


def test_retrieve_node_returns_documents(monkeypatch):
    monkeypatch.setattr(nodes, "get_index_state", fake_index_state)
    monkeypatch.setattr(nodes, "get_store", fake_store)
    monkeypatch.setattr(nodes, "get_embeddings", lambda: FakeEmbeddings())

    result = nodes.retrieve_node(
        {
            "question": "recharge leave",
            "top_k": 2,
            "retrieval_mode": "Dense",
            "rerank": False,
        }
    )

    assert result["documents"]
    assert result["documents"][0].metadata["doc_id"] == "handbook"


def test_retrieve_node_missing_index_returns_warning(monkeypatch):
    monkeypatch.setattr(nodes, "get_index_state", lambda: None)
    result = nodes.retrieve_node({"question": "q", "top_k": 2})
    assert result["documents"] == []


def test_grade_node_keeps_relevant_documents(monkeypatch):
    model = FakeModel(
        structured=GradeBatch(relevant_indices=[1], reason="one relevant")
    )
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.grade_node({"question": "q", "documents": two_chunks()})
    assert [chunk.id for chunk in result["relevant_documents"]] == ["handbook:0:0"]


def test_grade_node_falls_back_to_all_on_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())
    result = nodes.grade_node({"question": "q", "documents": two_chunks()})
    assert len(result["relevant_documents"]) == 2
    assert "Grader unavailable" in result["verification_reason"]


def test_grade_node_without_documents_returns_empty(monkeypatch):
    result = nodes.grade_node({"question": "q", "documents": []})
    assert result["relevant_documents"] == []
    assert "No retrieved chunks" in result["verification_reason"]


def test_rewrite_node_increments_and_updates_question(monkeypatch):
    model = FakeModel(structured=RewrittenQuestion(question="better query"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.rewrite_node({"question": "q", "rewrite_count": 0})
    assert result["question"] == "better query"
    assert result["rewrite_count"] == 1


def test_web_search_node_normalizes_results(monkeypatch):
    class FakeTavily:
        def __init__(self, **kwargs):
            pass

        def invoke(self, payload):
            return {
                "results": [
                    {
                        "title": "Artemis status",
                        "url": "https://nasa.example/artemis",
                        "content": "Artemis III is scheduled for 2027.",
                        "score": 0.7,
                    }
                ]
            }

    monkeypatch.setattr(nodes, "TavilySearch", FakeTavily)
    monkeypatch.setattr(nodes, "get_api_key", lambda name: "test-key")
    result = nodes.web_search_node({"question": "q", "max_web_results": 1})

    assert result["web_documents"][0].metadata["source"] == "web"
    assert result["web_documents"][0].metadata["url"] == "https://nasa.example/artemis"
    assert result["web_search_used"] is True


def test_web_search_node_missing_key_returns_warning(monkeypatch):
    monkeypatch.setattr(nodes, "get_api_key", lambda name: None)
    result = nodes.web_search_node({"question": "q", "max_web_results": 1})
    assert result["web_documents"] == []
    assert result["web_search_used"] is True
    assert "TAVILY_API_KEY" in result["verification_reason"]


def test_web_search_node_failure_returns_warning(monkeypatch):
    class BrokenTavily:
        def __init__(self, **kwargs):
            pass

        def invoke(self, payload):
            raise RuntimeError("tavily down")

    monkeypatch.setattr(nodes, "TavilySearch", BrokenTavily)
    monkeypatch.setattr(nodes, "get_api_key", lambda name: "test-key")
    result = nodes.web_search_node({"question": "q", "max_web_results": 1})
    assert result["web_documents"] == []
    assert result["web_search_used"] is True
    assert "Web search failed" in result["verification_reason"]
