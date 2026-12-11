"""Ask page chat and trace tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agentic_rag import session
from agentic_rag.runner import TurnResult
from agentic_rag.trace import RunSummary, step_event
from agentic_rag.views import ask as ask_view
from tests.fakes import fake_chat_record, fake_index_state, fake_trace_record

ASK_APP = Path(__file__).resolve().parent / "pages" / "ask_app.py"


def _seed_chat(app, messages, traces=None, title="Test chat") -> None:
    chat = fake_chat_record(
        "chat-1",
        title=title,
        messages=messages,
        traces=traces or [],
    )
    app.session_state[session.CHATS] = {chat["id"]: chat}
    app.session_state[session.ACTIVE_CHAT] = chat["id"]


def test_ask_page_empty_state_shows_index_warning(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", lambda: None)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("index" in warning.value.lower() for warning in app.warning)
    assert not app.chat_input


def test_ask_page_stale_index_shows_rebuild_warning(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)
    monkeypatch.setattr(ask_view, "index_is_stale", lambda meta: True)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("stale" in warning.value.lower() for warning in app.warning)
    assert not app.chat_input


def test_ask_page_empty_chat_shows_example_pills(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert app.get("pills")


def test_ask_page_example_pill_runs_one_turn(monkeypatch):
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
                trace=RunSummary(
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
                ),
            ),
        }

    monkeypatch.setattr(ask_view, "run_turn", fake_run_turn)

    app = AppTest.from_file(ASK_APP, default_timeout=10)
    app.session_state["ask_examples_knowledge_base"] = (
        "How many recharge days do Orrery Labs employees get, and when do they expire?"
    )
    app.run()

    assert not app.exception
    chat = app.session_state[session.CHATS][app.session_state[session.ACTIVE_CHAT]]
    messages = chat["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert chat["title"].startswith("How many recharge days")


def test_ask_page_seeded_history_renders_sources(monkeypatch):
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
                "trace": RunSummary(
                    steps=[],
                    route="knowledge_base",
                    route_reason="internal",
                    loops=0,
                    elapsed_ms=100,
                    web_used=False,
                    grounded=True,
                    useful=True,
                    verification_reason="supported",
                    standalone_question=None,
                ),
            },
        ],
    )
    app.run()

    assert not app.exception
    assert any("hi" in markdown.value for markdown in app.markdown)
    assert app.chat_input


def test_ask_page_seeded_history_renders_trace_button(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    _seed_chat(
        app,
        [
            {"role": "user", "content": "How many recharge days?"},
            {
                "role": "assistant",
                "content": "15 days.",
                "sources": [],
                "trace_id": "t1",
            },
        ],
        traces=[
            fake_trace_record(
                "t1", question="How many recharge days?", answer="15 days."
            )
        ],
    )
    app.run()

    assert not app.exception
    button = next(
        button for button in app.button if button.label == "View full trace"
    )
    button.click().run()

    assert not app.exception
    chat = app.session_state[session.CHATS][app.session_state[session.ACTIVE_CHAT]]
    assert chat["selected_trace"] == "t1"


def test_ask_page_missing_key_shows_setup_and_history(monkeypatch):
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


def test_ask_page_processes_pending_question(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", fake_index_state)

    def fake_run_turn(question, history, settings, graph=None):
        yield {
            "type": "trace",
            "event": step_event("route", "route", "complete", "Knowledge base"),
        }
        result = TurnResult(
            answer="Answer [K1].",
            sources=[{"label": "K1", "title": "Handbook", "location": "Time off"}],
            trace=RunSummary(
                steps=[
                    step_event("route", "route", "complete", "Knowledge base"),
                ],
                route="knowledge_base",
                route_reason="internal",
                loops=0,
                elapsed_ms=100,
                web_used=False,
                grounded=True,
                useful=True,
                verification_reason="supported",
                standalone_question=None,
            ),
        )
        yield {"type": "final", "result": result}

    monkeypatch.setattr(ask_view, "run_turn", fake_run_turn)

    app = AppTest.from_file(ASK_APP, default_timeout=60)
    app.session_state[session.PENDING_QUESTION] = "How many recharge days?"
    app.run()

    assert not app.exception
    chat = app.session_state[session.CHATS][app.session_state[session.ACTIVE_CHAT]]
    messages = chat["messages"]
    assert messages[0]["role"] == "user"
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == "Answer [K1]."
    assert len(chat["traces"]) == 1
    assert messages[-1]["trace_id"] == chat["traces"][0]["id"]
