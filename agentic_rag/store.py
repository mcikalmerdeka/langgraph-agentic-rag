"""Persistent Chroma collection and index metadata."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import chromadb

from .config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_META_PATH,
)
from .documents import Chunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexMeta:
    """Metadata describing one built index."""

    built_at: str
    document_count: int
    chunk_count: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    source_hash: str


def load_index_meta(path: Path | str = INDEX_META_PATH) -> IndexMeta | None:
    """Load index metadata, returning None when it does not exist."""
    meta_path = Path(path)
    if not meta_path.exists():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed index metadata: {meta_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Malformed index metadata: {meta_path}")
    try:
        return IndexMeta(**payload)
    except TypeError as exc:
        raise ValueError(f"Malformed index metadata: {meta_path}") from exc


def save_index_meta(meta: IndexMeta, path: Path | str = INDEX_META_PATH) -> None:
    """Write index metadata atomically as human-readable JSON."""
    meta_path = Path(path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = meta_path.with_suffix(meta_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    temp_path.replace(meta_path)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Keep only scalar values Chroma can store."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[str(key)] = value
        else:
            clean[str(key)] = str(value)
    return clean


class KnowledgeStore:
    """A persistent Chroma collection for the Orrery Labs corpus."""

    def __init__(
        self,
        persist_dir: Path | str = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION,
        client: chromadb.ClientAPI | None = None,
    ):
        self._client = client or chromadb.PersistentClient(path=str(persist_dir))
        self._collection_name = collection_name
        self._collection = self._get_or_create()

    def _get_or_create(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self):
        """Expose the underlying collection for read-only diagnostics."""
        return self._collection

    def count(self) -> int:
        """Return the number of stored chunks."""
        return int(self._collection.count())

    def reset(self) -> None:
        """Delete and recreate the collection."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:  # noqa: BLE001 - deleting an absent collection is harmless
            logger.debug("No collection %s to delete", self._collection_name)
        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Add chunks and their precomputed embeddings."""
        if not chunks:
            raise ValueError("No chunks to add to the vector store.")
        if len(chunks) != len(embeddings):
            raise ValueError("Embeddings must be a 2D array matching the chunk count.")

        self._collection.add(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=[list(vector) for vector in embeddings],
            metadatas=[_sanitize_metadata(chunk.metadata) for chunk in chunks],
        )

    def all_chunks(self) -> list[Chunk]:
        """Return every stored chunk in stored order."""
        result = self._collection.get(include=["documents", "metadatas"])
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        return [
            Chunk(id=str(chunk_id), text=str(text), metadata=dict(metadata or {}))
            for chunk_id, text, metadata in zip(ids, documents, metadatas)
        ]

    def query(
        self, query_embedding: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return the nearest chunks as (chunk, cosine similarity) pairs."""
        count = self.count()
        if count == 0:
            return []
        limit = max(1, min(k, count))
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[tuple[Chunk, float]] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            hits.append(
                (
                    Chunk(
                        id=str(chunk_id),
                        text=str(text),
                        metadata=dict(metadata or {}),
                    ),
                    similarity,
                )
            )
        return hits


__all__ = [
    "IndexMeta",
    "KnowledgeStore",
    "load_index_meta",
    "save_index_meta",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "EMBEDDING_MODEL",
]
