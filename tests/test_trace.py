"""Trace event merging and run summary tests."""

from __future__ import annotations

from agentic_rag.trace import emit, merge_event, step_event, steps_list, summarize


def test_merge_event_updates_step_in_place():
    steps = {}
    merge_event(steps, step_event("retrieve-0", "retrieve", "running", "Searching"))
    merge_event(
        steps,
        step_event("retrieve-0", "retrieve", "complete", "6 chunks", elapsed_ms=120),
    )

    assert len(steps) == 1
    assert steps["retrieve-0"]["status"] == "complete"
    assert steps["retrieve-0"]["elapsed_ms"] == 120


def test_steps_list_preserves_first_seen_order():
    steps = {}
    merge_event(steps, step_event("route", "route", "complete", "Knowledge base"))
    merge_event(steps, step_event("retrieve-0", "retrieve", "complete", "6 chunks"))
    assert [step["id"] for step in steps_list(steps)] == ["route", "retrieve-0"]


def test_summary_counts_rewrites_and_web_usage():
    steps = {}
    for event in [
        step_event("route", "route", "complete", "Knowledge base"),
        step_event("rewrite-1", "rewrite", "complete", "Rewritten"),
        step_event("web-search", "web_search", "complete", "3 results"),
        step_event("verify-1", "verify", "complete", "Grounded"),
    ]:
        merge_event(steps, event)

    summary = summarize(
        steps,
        {
            "route": "both",
            "route_reason": "internal plus external",
            "web_search_used": True,
            "grounded": True,
            "useful": True,
            "verification_reason": "supported",
            "question": "standalone question",
        },
        900,
    )

    assert summary.loops == 1
    assert summary.web_used is True
    assert summary.grounded is True
    assert summary.useful is True
    assert summary.elapsed_ms == 900
    assert summary.standalone_question == "standalone question"
    assert summary.route == "both"


def test_emit_is_safe_outside_a_stream():
    emit(step_event("route", "route", "complete", "ok"))
