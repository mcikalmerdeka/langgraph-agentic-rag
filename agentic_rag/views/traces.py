"""Traces page: inspect completed agent runs in full."""

from __future__ import annotations

from typing import Any

import streamlit as st

from agentic_rag import session, ui


def _verification_label(trace) -> str:
    if trace.grounded is True:
        return "Grounded"
    if trace.grounded is False:
        return "Unverified"
    return "Not checked"


def _overview_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(traces, start=1):
        trace = record["trace"]
        rows.append(
            {
                "#": index,
                "Question": str(record.get("question", ""))[:80],
                "Route": str(trace.route or "—").replace("_", " "),
                "Verification": _verification_label(trace),
                "Steps": len(trace.steps),
                "Elapsed": ui.format_elapsed(trace.elapsed_ms),
                "Created": str(record.get("created_at", ""))[:19].replace("T", " "),
            }
        )
    return rows


def _trace_label(index: int, record: dict[str, Any]) -> str:
    trace = record["trace"]
    route = str(trace.route or "—").replace("_", " ")
    return f"#{index} · {str(record.get('question', ''))[:70]} · {route}"


def _ask_link() -> None:
    try:
        st.page_link(
            "app_pages/ask.py",
            label="Ask a question",
            icon=":material/forum:",
        )
    except Exception:  # noqa: BLE001 - page links need st.navigation context
        st.caption("Open Ask from the top navigation.")


def render() -> None:
    """Render the completed-trace inspector."""
    session.init_state(st.session_state)
    traces = list(session.get_traces())

    st.subheader("Traces")
    st.caption(
        "Every completed answer keeps its plan, evidence, and verification for "
        "this session. Use View full trace under an answer on the Ask page to jump here."
    )

    if not traces:
        st.info("No completed traces yet. Ask a question first.")
        _ask_link()
        return

    st.dataframe(
        _overview_rows(traces),
        hide_index=True,
        width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(format="%d"),
            "Steps": st.column_config.NumberColumn(format="%d"),
        },
    )

    by_id = {record["id"]: record for record in traces}
    ids = list(by_id)
    selected = session.get_selected_trace()
    default_id = selected if selected in ids else ids[-1]
    selected_id = st.selectbox(
        "Inspect a trace",
        ids,
        index=ids.index(default_id),
        format_func=lambda trace_id: _trace_label(ids.index(trace_id) + 1, by_id[trace_id]),
    )
    session.set_selected_trace(selected_id)

    record = by_id[selected_id]
    trace = record["trace"]

    with st.container(border=True):
        st.subheader(str(record.get("question", "")))
        st.caption(
            f"Route: {str(trace.route or '—').replace('_', ' ')} · "
            f"{ui.format_elapsed(trace.elapsed_ms)} · "
            f"{str(record.get('created_at', ''))[:19].replace('T', ' ')}"
        )
        if record.get("standalone_question"):
            st.caption(f"Standalone query: {record['standalone_question']}")
        st.markdown("**Answer**")
        st.markdown(str(record.get("answer", "")))
        ui.render_sources(record.get("sources") or [], expanded=True)

    with st.container(border=True):
        st.subheader("Step-by-step trace")
        ui.render_trace(trace, show_details=True)

    _ask_link()
