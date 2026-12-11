"""LangGraph wiring for the agentic RAG workflow."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from .nodes import (
    direct_node,
    generate_node,
    grade_node,
    prepare_node,
    retrieve_node,
    rewrite_node,
    route_node,
    verify_node,
    web_search_node,
)
from .state import AgentState

PREPARE = "prepare"
ROUTE = "route"
RETRIEVE = "retrieve"
GRADE = "grade"
REWRITE = "rewrite"
WEB_SEARCH = "web_search"
GENERATE = "generate"
VERIFY = "verify"
DIRECT = "direct"


def after_route(state: dict[str, Any]) -> str:
    """Map the planner's route onto graph node names."""
    route = state.get("route")
    if route == "web_search":
        return WEB_SEARCH
    if route == "direct":
        return DIRECT
    return RETRIEVE


def after_grade(state: dict[str, Any]) -> str:
    """Decide whether to generate, rewrite, or fall back to web search."""
    if state.get("route") == "both":
        return WEB_SEARCH
    if state.get("relevant_documents"):
        return GENERATE
    if int(state.get("rewrite_count", 0)) < int(state.get("max_rewrites", 2)):
        return REWRITE
    if state.get("web_search_enabled", True):
        return WEB_SEARCH
    return GENERATE


def after_verify(state: dict[str, Any]) -> str:
    """Decide whether to end, regenerate, or add web evidence."""
    if not state.get("sources"):
        return END
    if state.get("grounded") is None:
        return END
    if state.get("grounded") and state.get("useful"):
        return END
    if (
        not state.get("useful")
        and int(state.get("generation_attempts", 1))
        < int(state.get("max_generation_attempts", 2))
    ):
        return GENERATE
    if (
        not state.get("grounded")
        and not state.get("web_search_used")
        and state.get("web_search_enabled", True)
    ):
        return WEB_SEARCH
    return END


def build_graph():
    """Build and compile the agentic RAG graph."""
    graph = StateGraph(AgentState)

    graph.add_node(PREPARE, prepare_node)
    graph.add_node(ROUTE, route_node)
    graph.add_node(RETRIEVE, retrieve_node)
    graph.add_node(GRADE, grade_node)
    graph.add_node(REWRITE, rewrite_node)
    graph.add_node(WEB_SEARCH, web_search_node)
    graph.add_node(GENERATE, generate_node)
    graph.add_node(VERIFY, verify_node)
    graph.add_node(DIRECT, direct_node)

    graph.set_entry_point(PREPARE)
    graph.add_edge(PREPARE, ROUTE)

    graph.add_conditional_edges(
        ROUTE,
        after_route,
        {
            RETRIEVE: RETRIEVE,
            WEB_SEARCH: WEB_SEARCH,
            DIRECT: DIRECT,
        },
    )
    graph.add_edge(RETRIEVE, GRADE)
    graph.add_conditional_edges(
        GRADE,
        after_grade,
        {
            GENERATE: GENERATE,
            REWRITE: REWRITE,
            WEB_SEARCH: WEB_SEARCH,
        },
    )
    graph.add_edge(REWRITE, RETRIEVE)
    graph.add_edge(WEB_SEARCH, GENERATE)
    graph.add_edge(GENERATE, VERIFY)
    graph.add_conditional_edges(
        VERIFY,
        after_verify,
        {
            END: END,
            GENERATE: GENERATE,
            WEB_SEARCH: WEB_SEARCH,
        },
    )
    graph.add_edge(DIRECT, END)

    return graph.compile()


rag_app = build_graph()


__all__ = [
    "PREPARE",
    "ROUTE",
    "RETRIEVE",
    "GRADE",
    "REWRITE",
    "WEB_SEARCH",
    "GENERATE",
    "VERIFY",
    "DIRECT",
    "after_route",
    "after_grade",
    "after_verify",
    "build_graph",
    "rag_app",
]
