"""End-to-end AppTest smoke coverage for all pages and failure paths."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agentic_rag import session
from agentic_rag.runner import TurnResult
from agentic_rag.trace import RunSummary, step_event
from agentic_rag.views import ask as ask_view
from agentic_rag.views import knowledge as knowledge_view
from tests.fakes import fake_chat_record, fake_index_state

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "streamlit_app.py"
ASK_APP = ROOT / "tests" / "pages" / "ask_app.py"
KNOWLEDGE_APP = ROOT / "tests" / "pages" / "knowledge_app.py"


def _seed_chat(app, messages) -> None:
    chat = fake_chat_record("chat-1", title="Test chat", messages=messages)
    app.session_state[session.CHATS] = {chat["id"]: chat}
    app.session_state[session.ACTIVE_CHAT] = chat["id"]


def _summary() -> RunSummary:
    return RunSummary(
        steps=[step_event("route", "route", "complete", "Knowledge base")],
        route="knowledge_base",
        route_reason="internal",
        loops=0,
        elapsed_ms=100,
        web_used=False,
        grounded=True,
        useful=True,
        verification_reason="supported",
        standalone_question=None,
    )


def test_entrypoint_boots_and_top_navigation_renders():
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()

    assert not app.exception
    assert app.title[0].value == "Agentic RAG Workbench"


def test_workflow_page_renders_graph_and_catalog():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    app.switch_page("app_pages/workflow.py").run()

    assert not app.exception
    assert any("How the agent works" in header.value for header in app.subheader)
    assert any("Node catalog" in header.value for header in app.subheader)
    assert app.get("dataframe")


def test_traces_page_renders_empty_state():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    app.switch_page("app_pages/traces.py").run()

    assert not app.exception
    assert any("Traces" in header.value for header in app.subheader)
    assert any("No completed traces" in info.value for info in app.info)


def test_ask_missing_index_shows_build_callout(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", lambda: None)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("index" in warning.value.lower() for warning in app.warning)
    assert not app.chat_input


def test_ask_missing_key_shows_setup_and_keeps_history(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)
    monkeypatch.setattr(ask_view, "get_api_key", lambda name: None)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    _seed_chat(
        app,
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi", "sources": []},
        ],
    )
    app.run()

    assert not app.exception
    assert any("OPENAI_API_KEY" in error.value for error in app.error)
    assert any("hello" in markdown.value for markdown in app.markdown)
    assert not app.chat_input


def test_knowledge_missing_key_build_shows_setup_guidance(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", lambda: None)
    monkeypatch.setattr(knowledge_view, "get_api_key", lambda name: None)

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()
    build = next(button for button in app.button if "Build index" in button.label)
    build.click().run()

    assert not app.exception
    assert any("OPENAI_API_KEY" in error.value for error in app.error)


def test_knowledge_with_index_renders_playground(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", fake_index_state)

    app = AppTest.from_file(KNOWLEDGE_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert app.get("dataframe")
    assert any(field.label == "Query" for field in app.text_input)


def test_ask_seeded_history_renders_sources_and_trace(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    _seed_chat(
        app,
        [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "hi",
                "sources": [
                    {"label": "K1", "title": "Handbook", "location": "Time off"}
                ],
                "trace": _summary(),
            },
        ],
    )
    app.run()

    assert not app.exception
    assert any("hi" in markdown.value for markdown in app.markdown)
    assert app.chat_input


def test_ask_fake_runner_stores_assistant_message(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)

    def fake_run_turn(question, history, settings, graph=None):
        yield {
            "type": "trace",
            "event": step_event("route", "route", "complete", "Knowledge base"),
        }
        yield {
            "type": "final",
            "result": TurnResult(
                answer="Answer [K1].",
                sources=[{"label": "K1", "title": "Handbook", "location": "Time off"}],
                trace=_summary(),
            ),
        }

    monkeypatch.setattr(ask_view, "run_turn", fake_run_turn)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.session_state[session.PENDING_QUESTION] = "How many recharge days?"
    app.run()

    assert not app.exception
    chat = app.session_state[session.CHATS][app.session_state[session.ACTIVE_CHAT]]
    messages = chat["messages"]
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == "Answer [K1]."
