"""Shared state for the agentic RAG graph."""

from __future__ import annotations

from typing import Any, TypedDict

from .documents import Chunk


class AgentState(TypedDict, total=False):
    """State passed between graph nodes.

    Lists are replaced by the node that owns them; no list reducer is used, so
    documents cannot duplicate across retries.
    """

    question: str
    original_question: str
    history: list[dict[str, str]]
    route: str
    route_reason: str
    documents: list[Chunk]
    relevant_documents: list[Chunk]
    web_documents: list[Chunk]
    rewrite_count: int
    max_rewrites: int
    # generation_attempts counts calls. The cap applies to pre-web attempts;
    # the web fallback gets one final generation after adding evidence.
    generation_attempts: int
    max_generation_attempts: int
    web_search_used: bool
    generation: str
    sources: list[dict[str, Any]]
    retry_note: str
    grounded: bool | None
    useful: bool | None
    verification_reason: str
    top_k: int
    retrieval_mode: str
    rerank: bool
    web_search_enabled: bool
    max_web_results: int
    effort: str
