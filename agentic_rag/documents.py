"""Knowledge-base loading, section-aware chunking, and source hashing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    KB_DIR,
    KBDocumentSpec,
)


@dataclass(frozen=True)
class LoadedDocument:
    """One markdown document with its manifest metadata."""

    spec: KBDocumentSpec
    text: str
    sections: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a knowledge-base or web document."""

    id: str
    text: str
    metadata: dict[str, Any]


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown on H2 headings, keeping the intro as Overview."""
    sections: list[tuple[str, str]] = []
    heading = "Overview"
    body: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            joined = "\n".join(body).strip()
            if joined:
                sections.append((heading, joined))
            heading = line[3:].strip()
            body = []
        else:
            body.append(line)

    joined = "\n".join(body).strip()
    if joined:
        sections.append((heading, joined))
    return sections


def _without_h1(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[1:]).strip()
    return text.strip()


def load_document(spec: KBDocumentSpec, base_dir: Path | str = KB_DIR) -> LoadedDocument:
    """Load one markdown document and parse its H2 sections."""
    path = Path(base_dir) / spec.file
    raw = path.read_text(encoding="utf-8-sig")
    text = _without_h1(raw)
    sections = tuple(heading for heading, _ in _split_sections(text))
    return LoadedDocument(spec=spec, text=text, sections=sections)


def load_documents(
    specs: Sequence[KBDocumentSpec], base_dir: Path | str = KB_DIR
) -> list[LoadedDocument]:
    """Load every declared document in manifest order."""
    return [load_document(spec, base_dir=base_dir) for spec in specs]


def chunk_documents(
    docs: Sequence[LoadedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split documents into overlapping chunks while preserving section metadata."""
    if not docs:
        raise ValueError("No documents to chunk.")
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than the chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    for document in docs:
        for section_index, (section, body) in enumerate(_split_sections(document.text)):
            pieces = [piece.strip() for piece in splitter.split_text(body)]
            for doc_chunk_index, piece in enumerate(piece for piece in pieces if piece):
                chunk_id = f"{document.spec.id}:{section_index}:{doc_chunk_index}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=piece,
                        metadata={
                            "chunk_id": chunk_id,
                            "doc_id": document.spec.id,
                            "title": document.spec.title,
                            "filename": document.spec.file,
                            "category": document.spec.category,
                            "section": section,
                            "section_index": section_index,
                            "doc_chunk_index": doc_chunk_index,
                            "source": "knowledge_base",
                        },
                    )
                )

    if not chunks:
        raise ValueError("Chunking produced no results. The documents may be empty.")

    total_chunks = len(chunks)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["total_chunks"] = total_chunks
    return chunks


def compute_source_hash(
    specs: Sequence[KBDocumentSpec], base_dir: Path | str = KB_DIR
) -> str:
    """Hash the manifest metadata and every source document."""
    digest = hashlib.sha256()
    root = Path(base_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        digest.update(manifest_path.read_bytes())
    for spec in specs:
        digest.update(
            f"{spec.id}|{spec.file}|{spec.title}|{spec.category}|{spec.summary}".encode(
                "utf-8"
            )
        )
        digest.update((root / spec.file).read_bytes())
    return digest.hexdigest()
