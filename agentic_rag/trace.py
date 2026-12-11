"""Trace events for live agent runs and the completed-run summary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

NODE_TITLES = {
    "prepare": "Understand the question",
    "route": "Plan the search",
    "retrieve": "Retrieve knowledge",
    "grade": "Grade evidence",
    "rewrite": "Rewrite the query",
    "web_search": "Search the web",
    "generate": "Write the answer",
    "verify": "Verify the answer",
    "direct": "Answer directly",
}

NODE_ICONS = {
    "prepare": ":material/psychology:",
    "route": ":material/route:",
    "retrieve": ":material/search:",
    "grade": ":material/fact_check:",
    "rewrite": ":material/edit_note:",
    "web_search": ":material/public:",
    "generate": ":material/auto_awesome:",
    "verify": ":material/verified:",
    "direct": ":material/bolt:",
}

STATUS_LABELS = {
    "running": "Running",
    "complete": "Complete",
    "warning": "Warning",
    "error": "Error",
}


def step_event(
    step_id: str,
    node: str,
    status: str,
    summary: str,
    *,
    detail: str = "",
    data: dict[str, Any] | None = None,
    iteration: int = 0,
    elapsed_ms: int | None = None,
) -> dict[str, Any]:
    """Build one trace step event."""
    return {
        "type": "step",
        "id": step_id,
        "node": node,
        "title": NODE_TITLES.get(node, node.replace("_", " ").title()),
        "status": status,
        "summary": summary,
        "detail": detail,
        "data": data or {},
        "iteration": iteration,
        "elapsed_ms": elapsed_ms,
    }


def emit(event: dict[str, Any]) -> None:
    """Emit a custom event when the graph is streaming; otherwise do nothing."""
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(event)
    except Exception:  # noqa: BLE001 - custom events are optional outside a stream
        return


def merge_event(steps: dict[str, dict[str, Any]], event: Mapping[str, Any]) -> None:
    """Merge a start/complete event into the step map, preserving order."""
    step_id = str(event.get("id") or "")
    if not step_id:
        return
    if step_id not in steps:
        steps[step_id] = {**event, "order": len(steps)}
        return
    existing = steps[step_id]
    merged = {**existing, **event}
    merged["order"] = existing.get("order", len(steps))
    steps[step_id] = merged


def steps_list(steps: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return steps in first-seen order."""
    return [dict(step) for step in sorted(steps.values(), key=lambda item: item.get("order", 0))]


@dataclass(frozen=True)
class RunSummary:
    """The durable summary of one agent turn."""

    steps: list[dict[str, Any]]
    route: str | None
    route_reason: str | None
    loops: int
    elapsed_ms: int
    web_used: bool
    grounded: bool | None
    useful: bool | None
    verification_reason: str | None
    standalone_question: str | None


def summarize(
    steps: Mapping[str, Mapping[str, Any]],
    captured: Mapping[str, Any],
    elapsed_ms: int,
) -> RunSummary:
    """Build a run summary from trace steps and captured state updates."""
    ordered = steps_list(steps)
    loops = sum(
        1
        for step in ordered
        if step.get("node") == "rewrite" and step.get("status") == "complete"
    )
    web_used = bool(captured.get("web_search_used")) or any(
        step.get("node") == "web_search" and step.get("status") == "complete"
        for step in ordered
    )
    question = captured.get("question")
    original = captured.get("original_question")
    standalone = str(question) if question and question != original else None

    return RunSummary(
        steps=ordered,
        route=captured.get("route"),
        route_reason=captured.get("route_reason"),
        loops=loops,
        elapsed_ms=elapsed_ms,
        web_used=web_used,
        grounded=captured.get("grounded"),
        useful=captured.get("useful"),
        verification_reason=captured.get("verification_reason"),
        standalone_question=standalone,
    )
