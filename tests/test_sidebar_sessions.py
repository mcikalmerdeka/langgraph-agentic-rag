"""Sidebar chat-session and settings tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agentic_rag import session
from tests.fakes import fake_chat_record, fake_trace_record

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def _seed(app, chats, active_id: str) -> None:
    app.session_state[session.CHATS] = {chat["id"]: chat for chat in chats}
    app.session_state[session.ACTIVE_CHAT] = active_id


def test_new_chat_creates_an_empty_session():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    original_id = app.session_state[session.ACTIVE_CHAT]

    next(button for button in app.button if button.label == "New chat").click().run()

    assert not app.exception
    chats = app.session_state[session.CHATS]
    assert len(chats) == 2
    new_id = app.session_state[session.ACTIVE_CHAT]
    assert new_id != original_id
    assert chats[new_id]["messages"] == []
    assert chats[new_id]["traces"] == []


def test_switch_chat_loads_its_messages():
    first = fake_chat_record(
        "c1",
        title="First chat",
        messages=[{"role": "user", "content": "first message"}],
        updated_at="2026-12-10T12:00:00+00:00",
    )
    second = fake_chat_record(
        "c2",
        title="Second chat",
        messages=[{"role": "user", "content": "second message"}],
        updated_at="2026-12-10T13:00:00+00:00",
    )
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    _seed(app, [first, second], "c2")
    app.run()

    next(button for button in app.button if button.key == "chat_c1").click().run()

    assert not app.exception
    assert app.session_state[session.ACTIVE_CHAT] == "c1"
    assert any("first message" in markdown.value for markdown in app.markdown)
    assert not any("second message" in markdown.value for markdown in app.markdown)


def test_delete_active_chat_selects_another():
    first = fake_chat_record("c1", title="First chat")
    second = fake_chat_record("c2", title="Second chat")
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    _seed(app, [first, second], "c2")
    app.run()

    next(button for button in app.button if button.key == "delete_c2").click().run()

    assert not app.exception
    chats = app.session_state[session.CHATS]
    assert "c2" not in chats
    assert app.session_state[session.ACTIVE_CHAT] == "c1"


def test_delete_only_chat_creates_a_fresh_one():
    only = fake_chat_record("c1", title="Only chat")
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    _seed(app, [only], "c1")
    app.run()

    next(button for button in app.button if button.key == "delete_c1").click().run()

    assert not app.exception
    chats = app.session_state[session.CHATS]
    assert len(chats) == 1
    assert app.session_state[session.ACTIVE_CHAT] in chats
    assert chats[app.session_state[session.ACTIVE_CHAT]]["messages"] == []


def test_switching_chat_changes_the_traces_page():
    first = fake_chat_record(
        "c1",
        title="First chat",
        traces=[fake_trace_record("t1", question="First trace", answer="A1")],
        updated_at="2026-12-10T12:00:00+00:00",
    )
    second = fake_chat_record(
        "c2",
        title="Second chat",
        traces=[fake_trace_record("t2", question="Second trace", answer="A2")],
        updated_at="2026-12-10T13:00:00+00:00",
    )
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    _seed(app, [first, second], "c2")
    app.run()
    app.switch_page("app_pages/traces.py").run()

    assert any("Second trace" in header.value for header in app.subheader)

    next(button for button in app.button if button.key == "chat_c1").click().run()

    assert not app.exception
    assert any("First trace" in header.value for header in app.subheader)
    assert not any("Second trace" in header.value for header in app.subheader)


def test_settings_are_in_a_popover():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert not app.exception
    assert app.get("popover")
    assert any(
        control.label == "Reasoning effort" for control in app.segmented_control
    )
    assert any(control.label == "Retrieval mode" for control in app.segmented_control)


def test_settings_change_updates_the_header_badge():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()

    control = next(
        control
        for control in app.segmented_control
        if control.label == "Reasoning effort"
    )
    control.set_value("High").run()

    assert not app.exception
    assert any("GPT-6 Luna · High" in markdown.value for markdown in app.markdown)


def test_reset_all_chats_creates_one_fresh_session():
    first = fake_chat_record("c1", title="First chat")
    second = fake_chat_record("c2", title="Second chat")
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    _seed(app, [first, second], "c2")
    app.run()

    next(
        button for button in app.button if button.label == "Reset all chats"
    ).click().run()
    next(
        button for button in app.button if button.label == "Reset everything"
    ).click().run()

    assert not app.exception
    chats = app.session_state[session.CHATS]
    assert len(chats) == 1
    assert app.session_state[session.ACTIVE_CHAT] in chats
