"""Knowledge base page tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agentic_rag import session
from agentic_rag.retrieval import RetrievalResult
from agentic_rag.views import knowledge as knowledge_view
from tests.fakes import FakeEmbeddings, fake_index_state, fake_store, hit

KNOWLEDGE_APP = Path(__file__).resolve().parent / "pages" / "knowledge_app.py"


def test_knowledge_page_shows_inventory_and_build_button(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", lambda: None)

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("Build index" in button.label for button in app.button)
    assert app.get("dataframe")


def test_knowledge_page_shows_stale_warning(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", fake_index_state)
    monkeypatch.setattr(knowledge_view, "index_is_stale", lambda meta: True)

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("stale" in warning.value.lower() for warning in app.warning)


def test_knowledge_page_stale_playground_is_disabled(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", fake_index_state)
    monkeypatch.setattr(knowledge_view, "index_is_stale", lambda meta: True)

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()

    assert not app.exception
    search = next(button for button in app.button if button.label == "Search chunks")
    assert search.disabled is True


def test_knowledge_page_retrieval_playground_runs(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", fake_index_state)
    monkeypatch.setattr(knowledge_view, "get_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(knowledge_view, "get_store", fake_store)
    monkeypatch.setattr(
        knowledge_view,
        "retrieve",
        lambda *args, **kwargs: RetrievalResult(
            query="recharge leave",
            hits=[hit(similarity=0.91)],
            notes=[],
            mode="Hybrid",
            reranked=False,
        ),
    )

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()

    query = next(field for field in app.text_input if field.label == "Query")
    query.set_value("recharge leave")
    search = next(button for button in app.button if button.label == "Search chunks")
    search.click().run()

    assert not app.exception
    assert app.session_state[session.PLAYGROUND_RESULT] is not None
