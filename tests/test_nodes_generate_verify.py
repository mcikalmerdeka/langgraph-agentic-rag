"""Generation, verification, and direct-answer node tests."""

from __future__ import annotations

import pytest

from agentic_rag import nodes
from agentic_rag.nodes import Verification
from tests.fakes import BrokenModel, FakeModel, handbook_chunk


def test_generate_node_includes_context_and_sources(monkeypatch):
    model = FakeModel(text="Atlas has three tiers [K1].")
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)

    result = nodes.generate_node(
        {
            "question": "What are the Atlas tiers?",
            "relevant_documents": [handbook_chunk()],
            "web_documents": [],
            "generation_attempts": 0,
            "effort": "Low",
        }
    )

    assert result["generation"] == "Atlas has three tiers [K1]."
    assert result["sources"][0]["label"] == "K1"
    assert result["generation_attempts"] == 1
    assert result["retry_note"] == ""
    assert "[K1]" in model.calls[0][-1].content


def test_generate_node_no_sources_returns_refusal(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "get_language_model",
        lambda effort: pytest.fail("must not call the model without sources"),
    )

    result = nodes.generate_node(
        {
            "question": "q",
            "relevant_documents": [],
            "web_documents": [],
            "generation_attempts": 0,
            "effort": "Low",
        }
    )

    assert "couldn't find" in result["generation"].lower()
    assert result["sources"] == []


def test_generate_node_passes_retry_note(monkeypatch):
    model = FakeModel(text="A better answer [K1].")
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)

    nodes.generate_node(
        {
            "question": "q",
            "relevant_documents": [handbook_chunk()],
            "web_documents": [],
            "generation_attempts": 1,
            "retry_note": "The previous answer did not resolve the question.",
            "effort": "High",
        }
    )

    assert "previous answer" in model.calls[0][-1].content


def test_verify_node_returns_verdict(monkeypatch):
    model = FakeModel(
        structured=Verification(grounded=True, useful=True, reason="supported")
    )
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)

    result = nodes.verify_node(
        {
            "question": "q",
            "generation": "a",
            "sources": [{"label": "K1", "title": "Handbook", "snippet": "text"}],
            "generation_attempts": 1,
        }
    )

    assert result["grounded"] is True
    assert result["useful"] is True
    assert result["verification_reason"] == "supported"
    assert result["retry_note"] == ""


def test_verify_node_returns_retry_note_when_not_useful(monkeypatch):
    model = FakeModel(
        structured=Verification(
            grounded=True,
            useful=False,
            reason="missing the expiry date",
        )
    )
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)

    result = nodes.verify_node(
        {
            "question": "q",
            "generation": "a",
            "sources": [{"label": "K1", "title": "Handbook", "snippet": "text"}],
            "generation_attempts": 1,
        }
    )

    assert result["useful"] is False
    assert result["retry_note"] == "missing the expiry date"


def test_verify_node_falls_back_on_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())

    result = nodes.verify_node(
        {
            "question": "q",
            "generation": "a",
            "sources": [{"label": "K1", "title": "Handbook", "snippet": "text"}],
            "generation_attempts": 1,
        }
    )

    assert result["grounded"] is None
    assert result["useful"] is None
    assert "Verifier unavailable" in result["verification_reason"]


def test_verify_node_without_sources_marks_unverified():
    result = nodes.verify_node(
        {"question": "q", "generation": "a", "sources": [], "generation_attempts": 1}
    )

    assert result["grounded"] is None
    assert result["useful"] is None
    assert "No sources" in result["verification_reason"]


def test_direct_node_returns_answer_without_sources(monkeypatch):
    model = FakeModel(text="I can search the Orrery Labs knowledge base or the web.")
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)

    result = nodes.direct_node({"question": "What can you do?", "effort": "Low"})

    assert result["generation"].startswith("I can search")
    assert result["sources"] == []
    assert result["grounded"] is True
    assert result["useful"] is True
