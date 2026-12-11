"""Agentic RAG Workbench — Streamlit composition root."""

import streamlit as st

from agentic_rag import runtime, session, ui
from agentic_rag.config import get_api_key, get_index_mode
from agentic_rag.models import EFFORT_LEVELS, MODEL_LABEL

st.set_page_config(
    page_title="Agentic RAG Workbench",
    page_icon=":material/hub:",
    layout="wide",
)

session.init_session_state()


@st.dialog("Reset all chats")
def confirm_reset() -> None:
    """Confirm clearing every chat and setting."""
    st.warning(
        "This clears every chat, trace, and setting for this browser session. "
        "The knowledge-base index is kept."
    )
    left, right = st.columns(2)
    if left.button("Reset everything", type="primary", width="stretch"):
        session.reset_session()
        st.rerun()
    if right.button("Cancel", width="stretch"):
        st.rerun()


def _go_to_ask() -> None:
    try:
        st.switch_page("app_pages/ask.py")
    except Exception:  # noqa: BLE001 - page switching needs st.navigation context
        st.rerun()


def _render_chat_list() -> None:
    with st.sidebar:
        st.caption(f"{MODEL_LABEL} · Agentic RAG")
        if st.button(
            "New chat",
            type="primary",
            icon=":material/add_comment:",
            width="stretch",
        ):
            session.new_chat()
            _go_to_ask()

        st.markdown("**Chats**")
        active_id = session.active_chat_id()
        for chat in session.list_chats():
            chat_id = chat["id"]
            columns = st.columns([4, 1], gap="small")
            if columns[0].button(
                session.chat_title(chat),
                key=f"chat_{chat_id}",
                type="primary" if chat_id == active_id else "secondary",
                width="stretch",
            ):
                session.select_chat(chat_id)
                st.rerun()
            if columns[1].button(
                "",
                key=f"delete_{chat_id}",
                icon=":material/delete:",
                help="Delete this chat",
            ):
                session.delete_chat(chat_id)
                st.rerun()

        st.caption("Sessions are in-memory and reset on refresh.")

        with st.popover(
            "Settings",
            icon=":material/settings:",
            width="stretch",
        ):
            st.segmented_control(
                "Reasoning effort",
                EFFORT_LEVELS,
                key=session.EFFORT,
                required=True,
                help="Higher effort is slower and costs more.",
            )
            st.segmented_control(
                "Retrieval mode",
                ["Hybrid", "Dense"],
                key=session.RETRIEVAL_MODE,
                required=True,
                help="Hybrid fuses dense and keyword search; Dense uses vectors only.",
            )
            st.slider("Top results", 1, 10, key=session.TOP_K)
            st.toggle("Rerank results", key=session.RERANK)
            st.toggle("Web fallback", key=session.WEB_ENABLED)
            with st.expander("Advanced", icon=":material/tune:"):
                st.slider("Max web results", 1, 5, key=session.MAX_WEB_RESULTS)
                st.caption("The agent rewrites up to two queries before web fallback.")

            st.caption(
                "Index mode: ephemeral (in-memory)"
                if get_index_mode() == "ephemeral"
                else "Index mode: persistent (local)"
            )
            if get_api_key("OPENAI_API_KEY"):
                st.caption("OpenAI key configured")
            else:
                st.warning("OPENAI_API_KEY is not configured.")
            if get_api_key("TAVILY_API_KEY"):
                st.caption("Tavily key configured")
            else:
                st.caption("Tavily key missing; web fallback will be unavailable.")

        if st.button(
            "Reset all chats",
            icon=":material/restart_alt:",
            type="tertiary",
            width="stretch",
        ):
            confirm_reset()


_render_chat_list()

if get_index_mode() == "ephemeral":
    with st.spinner("Preparing the in-memory knowledge base…"):
        index_state = runtime.get_index_state()
else:
    index_state = runtime.get_index_state()
st.title("Agentic RAG Workbench")
st.caption("Self-correcting retrieval over the Orrery Labs knowledge base.")
ui.render_header_badges(
    index_state,
    st.session_state[session.EFFORT],
    st.session_state[session.RETRIEVAL_MODE],
    st.session_state[session.RERANK],
    st.session_state[session.WEB_ENABLED],
    (len(session.get_messages()) + 1) // 2,
)

pages = [
    st.Page("app_pages/ask.py", title="Ask", icon=":material/forum:"),
    st.Page("app_pages/traces.py", title="Traces", icon=":material/timeline:"),
    st.Page("app_pages/knowledge.py", title="Knowledge base", icon=":material/database:"),
    st.Page("app_pages/workflow.py", title="Workflow", icon=":material/route:"),
]
page = st.navigation(pages, position="top")
page.run()
