"""Turn runner and stream aggregation tests."""

from __future__ import annotations

from agentic_rag.runner import TurnSettings, run_turn
from agentic_rag.trace import step_event


def _settings() -> TurnSettings:
    return TurnSettings(
        effort="Low",
        retrieval_mode="Hybrid",
        rerank=True,
        top_k=6,
        web_enabled=True,
        max_web_results=3,
    )


class FakeGraph:
    def __init__(self, events):
        self.events = events

    def stream(self, inputs, stream_mode, config):
        for mode, chunk in self.events:
            yield mode, chunk


def test_run_turn_aggregates_trace_and_final_answer():
    graph = FakeGraph(
        [
            ("custom", step_event("route", "route", "complete", "Knowledge base")),
            (
                "updates",
                {"route": {"route": "knowledge_base", "route_reason": "internal"}},
            ),
            (
                "custom",
                step_event("generate-1", "generate", "complete", "Answer ready"),
            ),
            (
                "updates",
                {
                    "generate": {
                        "generation": "Answer [K1].",
                        "sources": [{"label": "K1", "title": "Handbook"}],
                    }
                },
            ),
            ("updates", {"verify": {"grounded": True, "useful": True}}),
        ]
    )

    events = list(run_turn("q", [], _settings(), graph=graph))
    final = events[-1]

    assert final["type"] == "final"
    assert final["result"].answer == "Answer [K1]."
    assert final["result"].trace.route == "knowledge_base"
    assert final["result"].trace.grounded is True
    assert final["result"].trace.useful is True
    assert final["result"].sources[0]["label"] == "K1"
    assert any(event["type"] == "trace" for event in events)


def test_run_turn_reports_errors_without_raising():
    class BrokenGraph:
        def stream(self, *args, **kwargs):
            raise RuntimeError("provider down")

    events = list(run_turn("q", [], _settings(), graph=BrokenGraph()))
    final = events[-1]

    assert final["type"] == "final"
    assert "provider down" in final["result"].error
    assert final["result"].answer == ""


def test_run_turn_marks_missing_answer_as_error():
    graph = FakeGraph(
        [
            ("custom", step_event("route", "route", "complete", "Knowledge base")),
            ("updates", {"route": {"route": "knowledge_base"}}),
        ]
    )

    events = list(run_turn("q", [], _settings(), graph=graph))
    final = events[-1]

    assert final["type"] == "final"
    assert "did not produce an answer" in final["result"].error
