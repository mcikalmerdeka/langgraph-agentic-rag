"""Ask page: full-width chat with links to complete traces."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import streamlit as st

from agentic_rag import session, ui
from agentic_rag.config import get_api_key
from agentic_rag.models import MissingAPIKeyError
from agentic_rag.prompts import EXAMPLE_QUESTIONS
from agentic_rag.runner import TurnSettings, run_turn
from agentic_rag.runtime import build_index, get_index_state, index_is_stale


def _knowledge_page_link() -> None:
    """Render the Knowledge page link, or a caption outside navigation."""
    try:
        st.page_link(
            "app_pages/knowledge.py",
            label="Open Knowledge base",
            icon=":material/database:",
        )
    except Exception:  # noqa: BLE001 - page links need st.navigation context
        st.caption("Open the Knowledge base page from the top navigation.")


def _open_trace(trace_id: str) -> None:
    """Select one trace and switch to the Traces page."""
    session.set_selected_trace(trace_id)
    try:
        st.switch_page("app_pages/traces.py")
    except Exception:  # noqa: BLE001 - page switching needs st.navigation context
        st.success("Trace selected. Open the Traces tab to inspect it.")


def _build() -> None:
    if not get_api_key("OPENAI_API_KEY"):
        st.error(
            "OPENAI_API_KEY is not configured, so the index cannot be built. "
            "Add it to .env or Streamlit secrets."
        )
        return
    try:
        with st.status("Building the knowledge-base index…", expanded=True) as status:
            build_index(progress=lambda message: status.update(label=message))
            status.update(label="Index ready", state="complete")
        st.toast("Knowledge-base index rebuilt.")
        st.rerun()
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - surface the setup error
        st.error(f"Could not build the index: {exc}")


def _settings() -> TurnSettings:
    return TurnSettings(
        effort=st.session_state[session.EFFORT],
        retrieval_mode=st.session_state[session.RETRIEVAL_MODE],
        rerank=st.session_state[session.RERANK],
        top_k=st.session_state[session.TOP_K],
        web_enabled=st.session_state[session.WEB_ENABLED],
        max_web_results=st.session_state[session.MAX_WEB_RESULTS],
    )


def _render_history() -> None:
    for message in session.get_messages():
        role = str(message.get("role", "assistant"))
        with st.chat_message(role):
            st.markdown(str(message.get("content", "")))
            if role != "assistant":
                continue

            sources = message.get("sources") or []
            if sources:
                ui.render_sources(sources)

            trace_id = message.get("trace_id")
            record = session.get_trace(trace_id) if trace_id else None
            run_trace = record.get("trace") if record else message.get("trace")
            if run_trace is None:
                continue

            if getattr(run_trace, "route", None) == "direct":
                st.caption("Direct answer · no retrieval.")
            ui.render_trace_summary(run_trace)
            if trace_id:
                if st.button(
                    "View full trace",
                    key=f"view_trace_{trace_id}",
                    icon=":material/timeline:",
                ):
                    _open_trace(trace_id)


def _render_examples() -> None:
    if session.get_messages():
        return

    st.markdown("**Try an example**")
    for category, questions in EXAMPLE_QUESTIONS.items():
        st.caption(category)
        key = f"ask_examples_{category.lower().replace(' ', '_')}"
        selected = st.pills(
            category,
            questions,
            key=key,
            label_visibility="collapsed",
        )
        if selected:
            session.set_pending_question(selected)
            break


def _run_prompt(prompt: str) -> None:
    question = prompt.strip()
    if not question:
        return

    prior = list(session.get_messages())
    session.set_messages([*prior, {"role": "user", "content": question}])
    with st.chat_message("user"):
        st.markdown(question)

    result = None
    with st.chat_message("assistant"):
        with st.status("Planning the search…", expanded=True) as status:
            try:
                for event in run_turn(question, prior, _settings()):
                    if event["type"] == "trace":
                        trace_event = event["event"]
                        status.update(
                            label=f"{trace_event.get('title', 'Working')}…"
                        )
                        st.write(
                            f"**{trace_event.get('title', 'Step')}** · "
                            f"{trace_event.get('summary', '')}"
                        )
                    elif event["type"] == "final":
                        result = event["result"]
            except Exception as exc:  # noqa: BLE001 - keep the run recoverable
                status.update(label="Run failed", state="error")
                st.error(f"Could not complete the run: {exc}")
                return

        if result is None:
            status.update(label="Run failed", state="error")
            st.error("The agent did not return a result.")
            return
        if result.error:
            status.update(label="Run failed", state="error")
            st.error(result.error)
            return

        st.markdown(result.answer)
        ui.render_sources(result.sources)
        if result.trace.route == "direct":
            st.caption("Direct answer · no retrieval.")
        status.update(label="Answer ready", state="complete")

    trace_id = uuid4().hex
    session.add_trace(
        {
            "id": trace_id,
            "question": question,
            "standalone_question": result.trace.standalone_question,
            "answer": result.answer,
            "sources": result.sources,
            "trace": result.trace,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    session.set_messages(
        [
            *session.get_messages(),
            {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "trace_id": trace_id,
            },
        ]
    )
    st.rerun()


def render() -> None:
    """Render the chat page."""
    session.init_state(st.session_state)
    index_state = get_index_state()

    if index_state is None:
        st.warning(
            "The knowledge base index is not built. Build it to enable retrieval "
            "and chat."
        )
        if st.button(
            "Build index",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            _build()
        st.caption("You can also build it from the Knowledge base page.")
        _knowledge_page_link()
        return

    if index_is_stale(index_state.meta):
        st.warning(
            "The knowledge base files or index settings changed. The index is "
            "stale. Rebuild it before chatting."
        )
        if st.button(
            "Rebuild index",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            _build()
        st.caption("You can also rebuild it from the Knowledge base page.")
        _knowledge_page_link()
        return

    trace_count = len(session.get_traces())
    st.caption(
        f"{trace_count} completed trace{'s' if trace_count != 1 else ''} this "
        "session · open the Traces tab to inspect every step."
    )

    _render_history()

    if not get_api_key("OPENAI_API_KEY"):
        st.error(
            "OPENAI_API_KEY is not configured, so chat cannot run. Add it to "
            ".env or Streamlit secrets, then restart the app."
        )
        st.code(
            "OPENAI_API_KEY=sk-...\n"
            '# Streamlit Secrets: OPENAI_API_KEY = "sk-..."',
            language="bash",
        )
        st.caption("Existing messages stay visible; add a key to continue.")
        return

    _render_examples()

    pending = session.pop_pending_question()
    if pending:
        _run_prompt(pending)
        return

    prompt = st.chat_input(
        "Ask about Orrery Labs or the wider world…",
        key="ask_chat_input",
    )
    if prompt:
        _run_prompt(prompt)
