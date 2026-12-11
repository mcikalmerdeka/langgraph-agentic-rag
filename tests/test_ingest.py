"""Ingest CLI tests."""

from __future__ import annotations

from types import SimpleNamespace

from scripts import ingest


def test_build_and_report_returns_counts(monkeypatch):
    specs = [SimpleNamespace(title=f"Document {index}") for index in range(8)]
    state = SimpleNamespace(
        chunks=[object() for _ in range(5)],
        meta=SimpleNamespace(
            embedding_model="text-embedding-3-small",
            built_at="2026-12-10T00:00:00+00:00",
        ),
    )
    monkeypatch.setattr(ingest, "load_manifest", lambda: specs)
    monkeypatch.setattr(ingest.services, "build_index", lambda progress=None: state)

    summary = ingest.build_and_report()

    assert summary["documents"] == 8
    assert summary["chunks"] == 5
    assert summary["titles"][0] == "Document 0"
