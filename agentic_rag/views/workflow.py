"""Workflow page: explain and visualize the agentic RAG graph."""

from __future__ import annotations

import streamlit as st

from agentic_rag.graph import rag_app
from agentic_rag.models import MODEL_LABEL

WORKFLOW_MERMAID = """
flowchart TD
    START([Start]) --> PREPARE[Prepare question]
    PREPARE --> ROUTE{Plan sources}
    ROUTE -->|Knowledge base| RETRIEVE[Retrieve chunks]
    ROUTE -->|Both| RETRIEVE
    ROUTE -->|Web search| WEB[Search the web]
    ROUTE -->|Direct| DIRECT[Answer directly]
    RETRIEVE --> GRADE{Grade evidence}
    GRADE -->|Relevant| GENERATE[Write answer]
    GRADE -->|Not relevant| REWRITE[Rewrite query]
    GRADE -->|Rewrites exhausted| WEB
    GRADE -->|Both: add web| WEB
    REWRITE --> RETRIEVE
    WEB --> GENERATE
    GENERATE --> VERIFY{Grounded and useful?}
    VERIFY -->|Yes| END([End])
    VERIFY -->|No, retry| GENERATE
    VERIFY -->|Not grounded| WEB
    DIRECT --> END
"""

NODE_CATALOG = [
    {
        "Node": "Prepare",
        "Purpose": "Resolve a follow-up into a standalone question.",
        "Inputs": "question, history",
        "Outputs": "standalone question",
        "Decision": "Rewrite only when chat history exists.",
    },
    {
        "Node": "Route",
        "Purpose": "Plan the source before any retrieval.",
        "Inputs": "question, web flag",
        "Outputs": "route, reason",
        "Decision": "Knowledge base, web, both, or direct.",
    },
    {
        "Node": "Retrieve",
        "Purpose": "Dense Chroma plus BM25, fused with RRF.",
        "Inputs": "question, settings",
        "Outputs": "chunks, ranks, notes",
        "Decision": "Optional FlashRank reranking.",
    },
    {
        "Node": "Grade",
        "Purpose": "Check each retrieved chunk for relevance.",
        "Inputs": "question, chunks",
        "Outputs": "relevant chunks, verdicts",
        "Decision": "Keep relevant chunks; rewrite if none.",
    },
    {
        "Node": "Rewrite",
        "Purpose": "Improve the query for another retrieval pass.",
        "Inputs": "question, attempt",
        "Outputs": "new question, count",
        "Decision": "Up to two rewrites before web fallback.",
    },
    {
        "Node": "Web search",
        "Purpose": "Tavily fallback for current or external facts.",
        "Inputs": "query, max results",
        "Outputs": "web chunks, URLs",
        "Decision": "Normalize results with URLs for citations.",
    },
    {
        "Node": "Generate",
        "Purpose": "Write a cited answer from the evidence.",
        "Inputs": "question, evidence, effort",
        "Outputs": "answer, sources, tokens",
        "Decision": "Refuse when no sources are available.",
    },
    {
        "Node": "Verify",
        "Purpose": "Check groundedness and usefulness.",
        "Inputs": "answer, sources",
        "Outputs": "grounded, useful, reason",
        "Decision": "Retry, add web evidence, or end.",
    },
    {
        "Node": "Direct",
        "Purpose": "Answer greetings and meta questions.",
        "Inputs": "question, effort",
        "Outputs": "answer",
        "Decision": "No retrieval, no citations.",
    },
]


def render() -> None:
    """Render the workflow explainer."""
    st.subheader("How the agent works")
    st.markdown(
        "Traditional RAG is a single pass: retrieve, then generate. This app is "
        "**agentic**: it plans a source, retrieves, grades the evidence, rewrites "
        "the query when the evidence is weak, falls back to the web, writes an "
        "answer, and verifies that the answer is grounded and useful."
    )
    st.mermaid_chart(WORKFLOW_MERMAID, width="stretch")
    st.caption("The loop is deliberate: weak evidence triggers another search, not a guess.")

    st.subheader("Node catalog")
    st.dataframe(NODE_CATALOG, hide_index=True, width="stretch")

    st.subheader("Reading the trace")
    with st.container(horizontal=True):
        st.badge("Complete", icon=":material/check_circle:", color="green")
        st.badge("Running", icon=":material/progress_activity:", color="blue")
        st.badge("Warning", icon=":material/warning:", color="orange")
        st.badge("Error", icon=":material/error:", color="red")
    st.caption(
        "Each step reports its decision, elapsed time, and inspectable evidence. "
        "The Ask page shows live progress; the Traces page keeps the full "
        "evidence for every completed run."
    )

    st.subheader("Model and retrieval")
    st.markdown(
        f"- **Model:** {MODEL_LABEL} (`gpt-6-luna`), effort None / Low / Medium / High.\n"
        "- **Embeddings:** OpenAI `text-embedding-3-small`.\n"
        "- **Retrieval:** Chroma dense search + BM25, fused with RRF (`k=60`).\n"
        "- **Reranker:** FlashRank `ms-marco-TinyBERT-L-2-v2` (optional).\n"
        "- **Web:** Tavily, used only when the plan or verification calls for it."
    )

    st.subheader("Limitations")
    st.markdown(
        "- The knowledge base is synthetic and read-only.\n"
        "- Chat history is session-only; a refresh clears it.\n"
        "- Answers are not token-streamed; the trace streams instead.\n"
        "- Verification can be wrong; the sources are the evidence.\n"
        "- Web search depends on Tavily availability and quota."
    )

    with st.expander("Actual compiled graph", icon=":material/schema:"):
        st.mermaid_chart(rag_app.get_graph().draw_mermaid(), width="stretch")

    st.caption(
        "Source: `agentic_rag/graph.py`, `agentic_rag/nodes.py`, "
        "`agentic_rag/retrieval.py`, and `agentic_rag/prompts.py`."
    )

    st.page_link(
        "app_pages/ask.py",
        label="Open the workbench",
        icon=":material/arrow_forward:",
    )
