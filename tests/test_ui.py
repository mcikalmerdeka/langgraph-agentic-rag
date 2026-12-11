"""Trace and source presentation helper tests."""

from __future__ import annotations

from agentic_rag.ui import format_elapsed, retrieval_rows, source_rows
from tests.fakes import hit


def test_format_elapsed():
    assert format_elapsed(999) == "999 ms"
    assert format_elapsed(1500) == "1.5 s"
    assert format_elapsed(65000) == "1m 5s"


def test_retrieval_rows_include_rank_and_scores():
    rows = retrieval_rows(
        [
            hit(
                chunk_id="a",
                similarity=0.9,
                dense_rank=1,
                lexical_rank=3,
                fused_score=0.03,
                rerank_score=0.8,
            )
        ]
    )
    assert rows[0]["Rank"] == 1
    assert rows[0]["Similarity"] == 0.9
    assert rows[0]["Dense"] == 1
    assert rows[0]["Keyword"] == 3
    assert rows[0]["RRF"] == 0.03
    assert rows[0]["Rerank"] == 0.8


def test_source_rows_preserve_labels_and_urls():
    rows = source_rows(
        [
            {
                "label": "K1",
                "kind": "knowledge_base",
                "title": "Handbook",
                "location": "Time off",
                "url": None,
                "score": 0.9,
            },
            {
                "label": "W1",
                "kind": "web",
                "title": "NASA",
                "location": "https://nasa.example",
                "url": "https://nasa.example",
                "score": 0.7,
            },
        ]
    )
    assert rows[0]["Label"] == "K1"
    assert rows[0]["Type"] == "Knowledge base"
    assert rows[1]["Label"] == "W1"
    assert rows[1]["Type"] == "Web"
    assert rows[1]["Location"] == "https://nasa.example"
