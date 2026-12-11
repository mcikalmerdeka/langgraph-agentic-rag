"""Model builder tests."""

from __future__ import annotations

import pytest

from agentic_rag.models import (
    MissingAPIKeyError,
    build_embeddings,
    build_language_model,
)


def test_build_language_model_rejects_unknown_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="Unsupported effort"):
        build_language_model("Extreme")


def test_build_language_model_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        build_language_model("Low")


def test_build_language_model_uses_gpt_6_luna_and_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = build_language_model("High")
    assert model.model_name == "gpt-6-luna"
    assert model.reasoning_effort == "high"


def test_build_embeddings_uses_configured_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    embeddings = build_embeddings()
    assert embeddings.model == "text-embedding-3-small"
