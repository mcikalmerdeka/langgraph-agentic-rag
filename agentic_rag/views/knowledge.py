"""Knowledge base page: inventory, rebuild, and retrieval playground."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

import streamlit as st

from agentic_rag import session, ui
from agentic_rag.config import EMBEDDING_MODEL, get_api_key, load_manifest
from agentic_rag.models import MissingAPIKeyError
from agentic_rag.prompts import EXAMPLE_QUESTIONS
from agentic_rag.retrieval import RetrievalConfig, RetrievalResult, retrieve
from agentic_rag.runtime import (
    build_index,
    get_embeddings,
    get_index_state,
    get_reranker,
    get_store,
    index_is_stale,
)


def _format_built(meta) -> str:
    if meta is None:
        return "Not built"
    return meta.built_at[:19].replace("T", " ")


def _format_age(meta) -> str:
    if meta is None:
        return "—"
    try:
        built = datetime.fromisoformat(meta.built_at)
    except ValueError:
        return "—"
    if built.tzinfo is None:
        built = built.replace(tzinfo=timezone.utc)
    seconds = max(0, int((datetime.now(timezone.utc) - built).total_seconds()))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86_400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86_400}d ago"


def _inventory_rows(specs, index_state) -> list[dict]:
    counts = Counter()
    sections: dict[str, set[str]] = {}
    if index_state is not None:
        for chunk in index_state.chunks:
            doc_id = chunk.metadata.get("doc_id")
            counts[doc_id] += 1
            section = chunk.metadata.get("section")
            if section:
                sections.setdefault(doc_id, set()).add(section)
    return [
        {
            "ID": spec.id,
            "Title": spec.title,
            "Category": spec.category,
            "File": spec.file,
            "Chunks": counts.get(spec.id, 0),
            "Sections": len(sections.get(spec.id, set())),
        }
        for spec in specs
    ]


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


def _render_playground_result(result: RetrievalResult) -> None:
    st.dataframe(
        ui.retrieval_rows(result.hits),
        hide_index=True,
        width="stretch",
        column_config={
            "Similarity": st.column_config.NumberColumn(format="%.3f"),
            "RRF": st.column_config.NumberColumn(format="%.4f"),
            "Rerank": st.column_config.NumberColumn(format="%.4f"),
            "Preview": st.column_config.TextColumn(width="large"),
        },
    )
    for note in result.notes:
        st.caption(note)
    with st.expander("Retrieved chunks", icon=":material/library_books:"):
        for hit in result.hits:
            metadata = hit.chunk.metadata
            st.markdown(
                f"**{metadata.get('title', 'Chunk')}** · "
                f"{metadata.get('section', '')} · similarity {hit.similarity:.3f}"
            )
            st.text(hit.chunk.text[:800])


def _render_playground(index_state, stale: bool = False) -> None:
    with st.form("retrieval_playground"):
        query = st.text_input(
            "Query",
            placeholder="What does the handbook say about recharge leave?",
        )
        top_k = st.slider("Top results", 1, 10, value=6)
        mode = st.segmented_control(
            "Mode",
            ["Hybrid", "Dense"],
            default=st.session_state[session.RETRIEVAL_MODE],
        )
        rerank = st.toggle("Rerank", value=st.session_state[session.RERANK])
        if stale:
            st.caption("Rebuild the index to enable the retrieval playground.")
        submitted = st.form_submit_button(
            "Search chunks",
            type="primary",
            icon=":material/search:",
            disabled=stale,
        )

    if submitted:
        if stale:
            st.error("The index is stale. Rebuild it before searching.")
        elif index_state is None:
            st.error("Build the index before searching.")
        elif not query.strip():
            st.warning("Enter a query first.")
        else:
            try:
                embedding = get_embeddings().embed_query(query)
                config = RetrievalConfig(
                    mode=mode or "Hybrid",
                    rerank=bool(rerank),
                    top_k=int(top_k),
                )
                reranker = get_reranker() if config.rerank else None
                result = retrieve(
                    query,
                    embedding,
                    get_store(),
                    index_state,
                    config,
                    reranker,
                )
                st.session_state[session.PLAYGROUND_RESULT] = result
            except Exception as exc:  # noqa: BLE001 - show the provider error
                st.error(f"Search failed: {exc}")

    result = st.session_state.get(session.PLAYGROUND_RESULT)
    if result is not None:
        _render_playground_result(result)
    else:
        st.caption("Run a query to compare dense, keyword, RRF, and rerank scores.")


def render() -> None:
    """Render the knowledge-base page."""
    session.init_state(st.session_state)
    index_state = get_index_state()
    specs = load_manifest()

    st.subheader("Knowledge base")
    st.caption(
        "Synthetic Orrery Labs documentation. The index is a local Chroma "
        "collection; rebuild it after changing the documents."
    )

    columns = st.columns(4)
    columns[0].metric("Documents", len(specs))
    columns[1].metric("Chunks", len(index_state.chunks) if index_state else 0)
    columns[2].metric("Embedding", EMBEDDING_MODEL)
    columns[3].metric(
        "Index age",
        _format_age(index_state.meta if index_state else None),
    )

    stale = index_state is not None and index_is_stale(index_state.meta)
    if index_state is None:
        st.warning(
            "The knowledge base index is not built. Build it to enable retrieval "
            "and chat."
        )
    elif stale:
        st.warning(
            "The knowledge base files or index settings changed. The index is "
            "stale. Rebuild it before searching or chatting."
        )

    if st.button(
        "Build index" if index_state is None else "Rebuild index",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    ):
        _build()

    st.subheader("Documents")
    st.dataframe(
        _inventory_rows(specs, index_state),
        hide_index=True,
        width="stretch",
        column_config={
            "Chunks": st.column_config.NumberColumn(format="%d"),
            "Sections": st.column_config.NumberColumn(format="%d"),
        },
    )
    if index_state is not None:
        st.caption(
            f"Built {_format_built(index_state.meta)} · "
            f"Source hash: `{index_state.meta.source_hash[:16]}…`"
        )

    st.subheader("Retrieval playground")
    _render_playground(index_state, stale)

    st.subheader("Try an example")
    for category in ("Knowledge base", "Both"):
        selected = st.pills(
            category,
            EXAMPLE_QUESTIONS[category],
            key=f"knowledge_examples_{category}",
            label_visibility="collapsed",
        )
        if selected:
            session.set_pending_question(selected)
            st.switch_page("app_pages/ask.py")
