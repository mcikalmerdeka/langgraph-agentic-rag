"""Rebuild the Orrery Labs knowledge-base index."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_rag import services  # noqa: E402
from agentic_rag.config import CHROMA_DIR, load_manifest  # noqa: E402


def build_and_report(progress=None) -> dict:
    """Build the index through the application service path."""
    specs = load_manifest()
    state = services.build_index(progress=progress)
    return {
        "documents": len(specs),
        "titles": [spec.title for spec in specs],
        "chunks": len(state.chunks),
        "embedding_model": state.meta.embedding_model,
        "built_at": state.meta.built_at,
        "index_path": str(CHROMA_DIR),
    }


def main() -> None:
    """Build the index and print a summary."""
    summary = build_and_report(progress=print)
    print("=" * 60)
    print("Orrery Labs knowledge base")
    for title in summary["titles"]:
        print(f" - {title}")
    print(f"Documents: {summary['documents']}")
    print(f"Chunks: {summary['chunks']}")
    print(f"Embedding: {summary['embedding_model']}")
    print(f"Built: {summary['built_at']}")
    print(f"Index: {summary['index_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
