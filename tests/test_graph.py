"""Graph wiring and routing decision tests."""

from __future__ import annotations

from langgraph.graph import END

from agentic_rag.graph import (
    GENERATE,
    REWRITE,
    WEB_SEARCH,
    after_grade,
    after_verify,
    build_graph,
)


def test_after_grade_routes_to_generate_with_relevant_docs():
    assert (
        after_grade(
            {
                "route": "knowledge_base",
                "relevant_documents": [object()],
                "rewrite_count": 0,
            }
        )
        == GENERATE
    )


def test_after_grade_rewrites_when_empty_and_under_cap():
    assert (
        after_grade(
            {
                "route": "knowledge_base",
                "relevant_documents": [],
                "rewrite_count": 0,
                "max_rewrites": 2,
            }
        )
        == REWRITE
    )


def test_after_grade_uses_web_when_rewrites_exhausted():
    assert (
        after_grade(
            {
                "route": "knowledge_base",
                "relevant_documents": [],
                "rewrite_count": 2,
                "max_rewrites": 2,
                "web_search_enabled": True,
            }
        )
        == WEB_SEARCH
    )


def test_after_grade_generates_without_web_when_disabled():
    assert (
        after_grade(
            {
                "route": "knowledge_base",
                "relevant_documents": [],
                "rewrite_count": 2,
                "max_rewrites": 2,
                "web_search_enabled": False,
            }
        )
        == GENERATE
    )


def test_after_grade_both_always_adds_web():
    assert (
        after_grade(
            {
                "route": "both",
                "relevant_documents": [object()],
                "rewrite_count": 0,
                "web_search_enabled": True,
            }
        )
        == WEB_SEARCH
    )


def test_after_verify_retries_usefulness_then_ends():
    state = {
        "sources": [{}],
        "grounded": True,
        "useful": False,
        "generation_attempts": 1,
        "max_generation_attempts": 2,
        "web_search_used": False,
    }
    assert after_verify(state) == GENERATE
    state["generation_attempts"] = 2
    assert after_verify(state) == END


def test_after_verify_falls_back_to_web_when_not_grounded():
    state = {
        "sources": [{}],
        "grounded": False,
        "useful": True,
        "generation_attempts": 1,
        "max_generation_attempts": 2,
        "web_search_used": False,
        "web_search_enabled": True,
    }
    assert after_verify(state) == WEB_SEARCH


def test_after_verify_ends_when_web_already_used():
    state = {
        "sources": [{}],
        "grounded": False,
        "useful": True,
        "generation_attempts": 1,
        "max_generation_attempts": 2,
        "web_search_used": True,
        "web_search_enabled": True,
    }
    assert after_verify(state) == END


def test_after_verify_never_loops_without_sources():
    assert after_verify({"sources": [], "grounded": False, "useful": False}) == END


def test_after_verify_ends_when_verification_is_unavailable():
    assert (
        after_verify(
            {
                "sources": [{}],
                "grounded": None,
                "useful": None,
                "generation_attempts": 1,
                "web_search_used": False,
                "web_search_enabled": True,
            }
        )
        == END
    )


def test_after_verify_ends_when_grounded_and_useful():
    assert (
        after_verify(
            {"sources": [{}], "grounded": True, "useful": True, "generation_attempts": 1}
        )
        == END
    )


def test_after_verify_uses_web_after_two_usefulness_attempts():
    state = {
        "sources": [{}],
        "grounded": False,
        "useful": False,
        "generation_attempts": 2,
        "max_generation_attempts": 2,
        "web_search_used": False,
        "web_search_enabled": True,
    }
    assert after_verify(state) == WEB_SEARCH


def test_after_verify_ends_after_post_web_generation():
    state = {
        "sources": [{}],
        "grounded": False,
        "useful": False,
        "generation_attempts": 3,
        "max_generation_attempts": 2,
        "web_search_used": True,
        "web_search_enabled": True,
    }
    assert after_verify(state) == END


def test_build_graph_compiles_with_expected_nodes():
    graph = build_graph()
    names = set(graph.get_graph().nodes)
    assert {
        "prepare",
        "route",
        "retrieve",
        "grade",
        "rewrite",
        "web_search",
        "generate",
        "verify",
        "direct",
    } <= names
