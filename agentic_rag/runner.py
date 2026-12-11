"""Run one agent turn and aggregate its streamed trace."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Iterator

from .config import DEFAULT_MAX_GENERATION_ATTEMPTS, MAX_HISTORY_MESSAGES
from .graph import rag_app
from .trace import RunSummary, merge_event, summarize

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnSettings:
    """User-selected settings for one turn."""

    effort: str
    retrieval_mode: str
    rerank: bool
    top_k: int
    web_enabled: bool
    max_web_results: int
    max_rewrites: int = 2


@dataclass(frozen=True)
class TurnResult:
    """The durable result of one agent turn."""

    answer: str
    sources: list[dict[str, Any]]
    trace: RunSummary
    error: str | None = None


def run_turn(
    question: str,
    history: list[dict[str, str]],
    settings: TurnSettings,
    graph: Any = None,
) -> Iterator[dict[str, Any]]:
    """Stream trace events and node updates, ending with a TurnResult."""
    active_graph = graph or rag_app
    inputs: dict[str, Any] = {
        "question": question,
        "original_question": question,
        "history": history[-MAX_HISTORY_MESSAGES:],
        "rewrite_count": 0,
        "max_rewrites": settings.max_rewrites,
        "generation_attempts": 0,
        "max_generation_attempts": DEFAULT_MAX_GENERATION_ATTEMPTS,
        "web_search_used": False,
        "top_k": settings.top_k,
        "retrieval_mode": settings.retrieval_mode,
        "rerank": settings.rerank,
        "web_search_enabled": settings.web_enabled,
        "max_web_results": settings.max_web_results,
        "effort": settings.effort,
    }

    started = time.perf_counter()
    steps: dict[str, dict[str, Any]] = {}
    captured: dict[str, Any] = {}

    try:
        for mode, chunk in active_graph.stream(
            inputs,
            stream_mode=["updates", "custom"],
            config={"recursion_limit": 25},
        ):
            if mode == "custom":
                if isinstance(chunk, dict) and chunk.get("type") == "step":
                    merge_event(steps, chunk)
                    yield {"type": "trace", "event": chunk}
            elif mode == "updates" and isinstance(chunk, dict):
                for node, update in chunk.items():
                    if isinstance(update, dict):
                        captured.update(update)
                        yield {"type": "node", "node": node, "update": update}

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        summary = summarize(steps, captured, elapsed_ms)
        answer = str(captured.get("generation") or "").strip()
        sources = list(captured.get("sources") or [])
        if not answer:
            yield {
                "type": "final",
                "result": TurnResult(
                    answer="",
                    sources=sources,
                    trace=summary,
                    error="The agent did not produce an answer.",
                ),
            }
            return

        yield {
            "type": "final",
            "result": TurnResult(answer=answer, sources=sources, trace=summary),
        }
    except Exception as exc:  # noqa: BLE001 - surface the failure in the UI
        logger.exception("Agent turn failed")
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        summary = summarize(steps, captured, elapsed_ms)
        yield {
            "type": "final",
            "result": TurnResult(
                answer="",
                sources=[],
                trace=summary,
                error=str(exc),
            ),
        }


__all__ = ["TurnSettings", "TurnResult", "run_turn"]
