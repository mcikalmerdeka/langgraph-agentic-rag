"""Prepare and route node tests."""

from __future__ import annotations

import pytest

from agentic_rag import nodes
from agentic_rag.nodes import CondensedQuestion, RouteDecision
from tests.fakes import BrokenModel, FakeModel


def test_prepare_without_history_keeps_question(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "get_language_model",
        lambda effort: pytest.fail("must not call the model without history"),
    )
    result = nodes.prepare_node({"question": "What is Atlas?", "history": []})
    assert result["question"] == "What is Atlas?"


def test_prepare_with_history_rewrites_question(monkeypatch):
    model = FakeModel(
        structured=CondensedQuestion(question="What are Atlas connectors?")
    )
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.prepare_node(
        {
            "question": "What about its connectors?",
            "history": [{"role": "user", "content": "Explain Atlas"}],
        }
    )
    assert result["question"] == "What are Atlas connectors?"
    assert result["original_question"] == "What about its connectors?"


def test_prepare_falls_back_on_model_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())
    result = nodes.prepare_node(
        {
            "question": "What about its connectors?",
            "history": [{"role": "user", "content": "Explain Atlas"}],
        }
    )
    assert result["question"] == "What about its connectors?"


def test_route_returns_structured_decision(monkeypatch):
    model = FakeModel(structured=RouteDecision(route="web_search", reason="current"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.route_node({"question": "weather", "web_search_enabled": True})
    assert result["route"] == "web_search"
    assert result["route_reason"] == "current"


def test_route_downgrades_web_when_disabled(monkeypatch):
    model = FakeModel(structured=RouteDecision(route="web_search", reason="current"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.route_node({"question": "weather", "web_search_enabled": False})
    assert result["route"] == "knowledge_base"
    assert "web" in result["route_reason"].lower()


def test_route_falls_back_to_knowledge_base_on_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())
    result = nodes.route_node({"question": "anything", "web_search_enabled": True})
    assert result["route"] == "knowledge_base"
    assert "default" in result["route_reason"].lower()
