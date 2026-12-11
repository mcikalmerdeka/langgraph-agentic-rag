"""App boot smoke test."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_app_boots_without_exception():
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()

    assert not app.exception
    assert app.title[0].value == "Agentic RAG Workbench"
    assert app.sidebar


def test_workflow_page_renders():
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    app.switch_page("app_pages/workflow.py").run()

    assert not app.exception
    assert any("How the agent works" in header.value for header in app.subheader)
