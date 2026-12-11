"""Traces page tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agentic_rag import session
from tests.fakes import fake_chat_record, fake_trace_record

TRACES_APP = Path(__file__).resolve().parent / "pages" / "traces_app.py"


def _seed_traces(app, records, selected_trace=None) -> None:
    chat = fake_chat_record(
        "chat-1",
        title="Test chat",
        traces=records,
        selected_trace=selected_trace,
    )
    app.session_state[session.CHATS] = {chat["id"]: chat}
    app.session_state[session.ACTIVE_CHAT] = chat["id"]


def test_traces_page_empty_state():
    app = AppTest.from_file(TRACES_APP, default_timeout=60)
    app.run()

    assert not app.exception
    assert any("No completed traces" in info.value for info in app.info)


def test_traces_page_shows_latest_trace_by_default():
    first = fake_trace_record("t1", question="First question", answer="First answer")
    second = fake_trace_record("t2", question="Second question", answer="Second answer")

    app = AppTest.from_file(TRACES_APP, default_timeout=60)
    _seed_traces(app, [first, second])
    app.run()

    assert not app.exception
    assert app.selectbox
    assert any("Second question" in header.value for header in app.subheader)
    assert any("Second answer" in markdown.value for markdown in app.markdown)
    assert app.get("dataframe")
    assert any("6 chunks · Hybrid" in caption.value for caption in app.caption)


def test_traces_page_opens_selected_trace():
    first = fake_trace_record("t1", question="First question", answer="First answer")
    second = fake_trace_record("t2", question="Second question", answer="Second answer")

    app = AppTest.from_file(TRACES_APP, default_timeout=60)
    _seed_traces(app, [first, second], selected_trace="t1")
    app.run()

    assert not app.exception
    assert any("First question" in header.value for header in app.subheader)
    assert not any("Second question" in header.value for header in app.subheader)
