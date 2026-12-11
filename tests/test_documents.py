"""Knowledge-base loading, chunking, hashing, and context tests."""

from __future__ import annotations

import json

import pytest

from agentic_rag.config import ManifestError, load_manifest
from agentic_rag.documents import (
    Chunk,
    chunk_documents,
    compute_source_hash,
    load_documents,
)
from agentic_rag.prompts import build_context


def test_manifest_loads_eight_documents():
    specs = load_manifest()
    assert len(specs) == 8
    assert {spec.id for spec in specs} == {
        "handbook",
        "atlas",
        "beacon",
        "cinder",
        "security",
        "onboarding",
        "atlas42",
        "kestrel",
    }


def test_manifest_rejects_duplicate_ids(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {"id": "a", "file": "a.md", "title": "A", "category": "X", "summary": "S"},
                    {"id": "a", "file": "b.md", "title": "B", "category": "X", "summary": "S"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="Duplicate"):
        load_manifest(manifest)


def test_section_chunking_keeps_heading_metadata():
    docs = load_documents(load_manifest())
    chunks = chunk_documents(docs)
    assert chunks
    assert all(chunk.metadata["section"] for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] == chunk.id for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert any(chunk.metadata["section"] == "Time off" for chunk in chunks)
    assert all(chunk.metadata["source"] == "knowledge_base" for chunk in chunks)


def test_source_hash_changes_when_document_changes(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## One\n\nAlpha\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {"id": "a", "file": "a.md", "title": "A", "category": "X", "summary": "S"}
                ]
            }
        ),
        encoding="utf-8",
    )
    specs = load_manifest(manifest)
    before = compute_source_hash(specs, base_dir=tmp_path)
    (tmp_path / "a.md").write_text("# A\n\n## One\n\nBeta\n", encoding="utf-8")
    after = compute_source_hash(specs, base_dir=tmp_path)
    assert before != after


def test_build_context_labels_knowledge_and_web_sources():
    chunks = [
        Chunk(
            id="k1",
            text="Recharge leave is 15 days.",
            metadata={
                "source": "knowledge_base",
                "title": "Orrery Labs employee handbook",
                "filename": "00_company_handbook.md",
                "section": "Time off",
                "chunk_index": 3,
                "total_chunks": 20,
            },
        ),
        Chunk(
            id="w1",
            text="Artemis III is scheduled for 2027.",
            metadata={
                "source": "web",
                "title": "NASA Artemis",
                "url": "https://nasa.example/artemis",
            },
        ),
    ]

    context = build_context(chunks)

    assert "[K1]" in context.text
    assert "[W1]" in context.text
    assert context.sources[0]["label"] == "K1"
    assert context.sources[0]["kind"] == "knowledge_base"
    assert "Time off" in context.sources[0]["location"]
    assert context.sources[0]["text"] == "Recharge leave is 15 days."
    assert context.sources[1]["label"] == "W1"
    assert context.sources[1]["url"] == "https://nasa.example/artemis"
