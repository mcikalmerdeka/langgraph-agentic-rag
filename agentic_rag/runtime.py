"""Streamlit-cached accessors for shared resources."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from . import services
from .retrieval import IndexState
from .store import IndexMeta


@st.cache_resource
def get_embeddings():
    return services.get_embeddings()


@st.cache_resource
def get_language_model(effort: str):
    return services.get_language_model(effort)


@st.cache_resource
def get_store():
    return services.get_store()


@st.cache_resource
def get_index_state() -> IndexState | None:
    return services.get_index_state()


@st.cache_resource
def get_reranker():
    return services.get_reranker()


def index_is_stale(meta: IndexMeta) -> bool:
    return services.index_is_stale(meta)


def build_index(progress: Callable[[str], None] | None = None) -> IndexState:
    """Rebuild the index and clear the Streamlit resource caches."""
    state = services.build_index(progress)
    get_index_state.clear()
    get_store.clear()
    return state
