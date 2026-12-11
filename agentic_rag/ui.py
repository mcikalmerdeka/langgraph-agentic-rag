"""Shared presentation helpers for the Agentic RAG Workbench."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import streamlit as st

from .models import MODEL_LABEL
from .retrieval import RetrievalHit
from .trace import NODE_ICONS, STATUS_LABELS, RunSummary


def format_elapsed(ms: int) -> str:
    """Format milliseconds for a compact display."""
    if ms < 1000:
        return f"{ms} ms"
    if ms < 60_000:
        return f"{ms / 1000:.1f} s"
    minutes = ms // 60_000
    seconds = (ms % 60_000) // 1000
    return f"{minutes}m {seconds}s"


def source_rows(sources: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build display rows for source records."""
    rows: list[dict[str, Any]] = []
    for source in sources:
        kind = str(source.get("kind") or "knowledge_base")
        rows.append(
            {
                "Label": source.get("label", "—"),
                "Type": "Web" if kind == "web" else "Knowledge base",
                "Title": source.get("title", "—"),
                "Location": source.get("location", "—"),
                "Score": source.get("score"),
                "URL": source.get("url") or "",
            }
        )
    return rows


def retrieval_rows(hits: Sequence[RetrievalHit]) -> list[dict[str, Any]]:
    """Build the rank-comparison table for retrieved hits."""
    rows: list[dict[str, Any]] = []
    for rank, hit in enumerate(hits, start=1):
        metadata = hit.chunk.metadata
        rows.append(
            {
                "Rank": rank,
                "Similarity": hit.similarity,
                "Dense": hit.dense_rank,
                "Keyword": hit.lexical_rank,
                "RRF": hit.fused_score,
                "Rerank": hit.rerank_score,
                "Source": metadata.get("title") or metadata.get("filename") or "—",
                "Section": metadata.get("section") or "—",
                "Preview": hit.chunk.text[:100],
            }
        )
    return rows


def _status_badge(status: str) -> None:
    color = {
        "complete": "green",
        "running": "blue",
        "warning": "orange",
        "error": "red",
    }.get(status, "gray")
    st.badge(STATUS_LABELS.get(status, status.title()), color=color)


def render_header_badges(
    index_state,
    effort: str,
    retrieval_mode: str,
    rerank: bool,
    web_enabled: bool,
    chat_turns: int = 0,
) -> None:
    """Render the global status badges under the page title."""
    with st.container(horizontal=True):
        st.badge(
            f"{MODEL_LABEL} · {effort}",
            icon=":material/model_training:",
            color="blue",
        )
        if index_state is not None:
            st.badge(
                f"{len(index_state.chunks)} chunks",
                icon=":material/dataset:",
                color="green",
            )
        else:
            st.badge("No index", icon=":material/database:", color="gray")
        st.badge(
            f"{retrieval_mode} · rerank {'on' if rerank else 'off'}",
            icon=":material/search:",
            color="orange",
        )
        st.badge(
            "Web on" if web_enabled else "Web off",
            icon=":material/public:",
            color="violet" if web_enabled else "gray",
        )
        if chat_turns:
            st.badge(
                f"{chat_turns} turns",
                icon=":material/chat:",
                color="violet",
            )


def render_sources(
    sources: Sequence[Mapping[str, Any]], *, expanded: bool = False
) -> None:
    """Render the source table and optional excerpts."""
    if not sources:
        st.caption("No sources were returned.")
        return

    st.dataframe(
        source_rows(sources),
        hide_index=True,
        column_config={
            "Score": st.column_config.NumberColumn("Score", format="%.3f"),
            "URL": st.column_config.LinkColumn("URL"),
        },
    )
    with st.expander("Source excerpts", expanded=expanded, icon=":material/library_books:"):
        for source in sources:
            st.markdown(
                f"**[{source.get('label')}] {source.get('title', 'Source')}**"
            )
            st.caption(str(source.get("location", "")))
            st.text(str(source.get("snippet", "")))


def render_trace_summary(summary: RunSummary) -> None:
    """Render the compact verification summary."""
    st.caption(
        f"{len(summary.steps)} steps · {summary.loops} rewrites · "
        f"{format_elapsed(summary.elapsed_ms)} · {summary.route or '—'}"
    )
    with st.container(horizontal=True):
        if summary.grounded is True:
            st.badge("Grounded", icon=":material/verified:", color="green")
        elif summary.grounded is False:
            st.badge("Unverified", icon=":material/help:", color="orange")
        else:
            st.badge("Not checked", icon=":material/help:", color="gray")
        if summary.useful is True:
            st.badge("Useful", icon=":material/check_circle:", color="green")
        elif summary.useful is False:
            st.badge("Needs work", icon=":material/warning:", color="orange")
        if summary.web_used:
            st.badge("Web used", icon=":material/public:", color="violet")


def _render_step_data(step: Mapping[str, Any]) -> None:
    node = step.get("node")
    data = step.get("data") or {}

    if node == "prepare" and data.get("standalone_question"):
        st.code(data["standalone_question"], language="text")
    elif node == "route":
        if data.get("reason"):
            st.caption(str(data["reason"]))
    elif node == "retrieve":
        hits = data.get("hits") or []
        if hits:
            rows = [
                {
                    "Chunk": hit.get("chunk_id"),
                    "Title": hit.get("title"),
                    "Section": hit.get("section"),
                    "Similarity": hit.get("similarity"),
                    "Dense": hit.get("dense_rank"),
                    "Keyword": hit.get("lexical_rank"),
                    "RRF": hit.get("fused_score"),
                    "Rerank": hit.get("rerank_score"),
                    "Preview": hit.get("preview"),
                }
                for hit in hits
            ]
            st.dataframe(
                rows,
                hide_index=True,
                column_config={
                    "Similarity": st.column_config.NumberColumn(format="%.3f"),
                    "RRF": st.column_config.NumberColumn(format="%.4f"),
                    "Rerank": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            for hit in hits:
                label = (
                    f"{hit.get('chunk_id', 'chunk')} · "
                    f"{hit.get('title', 'Source')}"
                )
                with st.expander(f"Full chunk · {label}", icon=":material/article:"):
                    st.caption(
                        f"Section: {hit.get('section', '—')} · "
                        f"similarity {hit.get('similarity', '—')}"
                    )
                    st.text(str(hit.get("text") or hit.get("preview") or ""))
        for note in data.get("notes") or []:
            st.caption(str(note))
    elif node == "grade":
        verdicts = data.get("verdicts") or []
        if verdicts:
            st.dataframe(
                [
                    {
                        "Index": verdict.get("index"),
                        "Title": verdict.get("title"),
                        "Section": verdict.get("section"),
                        "Relevant": verdict.get("relevant"),
                        "Preview": verdict.get("preview"),
                    }
                    for verdict in verdicts
                ],
                hide_index=True,
            )
        if data.get("reason"):
            st.caption(str(data["reason"]))
    elif node == "rewrite":
        if data.get("from") and data.get("to"):
            st.code(f"{data['from']}\n→\n{data['to']}", language="text")
    elif node == "web_search":
        results = data.get("results") or []
        if results:
            st.dataframe(
                [
                    {
                        "Title": result.get("title"),
                        "URL": result.get("url"),
                        "Score": result.get("score"),
                        "Preview": result.get("preview"),
                    }
                    for result in results
                ],
                hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("URL")},
            )
            for result in results:
                with st.expander(
                    f"Web result · {result.get('title', 'Source')}",
                    icon=":material/public:",
                ):
                    st.caption(str(result.get("url", "")))
                    st.text(str(result.get("text") or result.get("preview") or ""))
    elif node == "generate":
        tokens = data.get("tokens") or {}
        if tokens:
            columns = st.columns(3)
            columns[0].metric("Prompt tokens", f"{tokens.get('prompt_tokens', 0):,}")
            columns[1].metric(
                "Completion tokens", f"{tokens.get('completion_tokens', 0):,}"
            )
            columns[2].metric("Total tokens", f"{tokens.get('total_tokens', 0):,}")
        if data.get("sources"):
            render_sources(data["sources"])
    elif node == "verify":
        if data.get("reason"):
            st.caption(str(data["reason"]))


def _render_step(step: Mapping[str, Any], show_details: bool) -> None:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            icon = NODE_ICONS.get(str(step.get("node")), ":material/circle:")
            st.markdown(f"{icon} **{step.get('title', 'Step')}**")
            _status_badge(str(step.get("status", "complete")))
        st.caption(str(step.get("summary", "")))
        if step.get("detail"):
            st.caption(str(step["detail"]))
        if show_details:
            _render_step_data(step)


def render_trace(summary: RunSummary, *, show_details: bool = False) -> None:
    """Render a completed run trace."""
    render_trace_summary(summary)
    columns = st.columns(4, vertical_alignment="center")
    columns[0].metric("Steps", len(summary.steps))
    columns[1].metric("Loops", summary.loops)
    columns[2].metric("Elapsed", format_elapsed(summary.elapsed_ms))
    columns[3].metric("Route", (summary.route or "—").replace("_", " "))

    for step in summary.steps:
        _render_step(step, show_details)
