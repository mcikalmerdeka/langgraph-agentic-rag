"""Streamlit-free cached services for models, storage, and indexing."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir
from typing import Callable

import chromadb

from .config import (
    CHROMA_COLLECTION,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_META_PATH,
    INDEX_MODE_EPHEMERAL,
    get_api_key,
    get_index_mode,
    load_manifest,
)
from .documents import chunk_documents, compute_source_hash, load_documents
from .models import build_embeddings, build_language_model
from .retrieval import BM25Index, FlashRankReranker, IndexState
from .store import IndexMeta, KnowledgeStore, load_index_meta, save_index_meta

logger = logging.getLogger(__name__)

_EPHEMERAL_STATE: IndexState | None = None
_EPHEMERAL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_embeddings():
    """Return the cached OpenAI embedding client."""
    return build_embeddings()


@lru_cache(maxsize=8)
def get_language_model(effort: str):
    """Return a cached GPT-6 Luna client for one effort level."""
    return build_language_model(effort)


@lru_cache(maxsize=1)
def get_store() -> KnowledgeStore:
    """Return the cached vector store for the active index mode."""
    if get_index_mode() == INDEX_MODE_EPHEMERAL:
        return KnowledgeStore(
            client=chromadb.EphemeralClient(),
            collection_name=CHROMA_COLLECTION,
        )
    return KnowledgeStore()


@lru_cache(maxsize=1)
def _load_persistent_index() -> IndexState | None:
    """Load the on-disk index, or None when it is absent or unreadable."""
    try:
        meta = load_index_meta()
    except ValueError:
        logger.exception("Could not read index metadata")
        return None
    if meta is None:
        return None
    store = get_store()
    if store.count() == 0:
        return None
    chunks = store.all_chunks()
    if not chunks:
        return None
    if meta.chunk_count and len(chunks) != meta.chunk_count:
        logger.warning(
            "Index chunk count mismatch: metadata=%s store=%s",
            meta.chunk_count,
            len(chunks),
        )
        return None
    return IndexState(chunks=chunks, bm25=BM25Index(chunks), meta=meta)


def _get_ephemeral_state() -> IndexState | None:
    """Build the in-memory index once per process, under a lock."""
    global _EPHEMERAL_STATE
    with _EPHEMERAL_LOCK:
        if _EPHEMERAL_STATE is None:
            if not get_api_key("OPENAI_API_KEY"):
                return None
            try:
                _EPHEMERAL_STATE = _build_index()
            except Exception:  # noqa: BLE001 - the UI shows a build error
                logger.exception("Could not build the ephemeral index")
                return None
        return _EPHEMERAL_STATE


def get_index_state() -> IndexState | None:
    """Return the active index, auto-building once in ephemeral mode."""
    if get_index_mode() == INDEX_MODE_EPHEMERAL:
        return _get_ephemeral_state()
    return _load_persistent_index()


@lru_cache(maxsize=1)
def get_reranker() -> FlashRankReranker:
    """Return the cached FlashRank reranker."""
    if get_index_mode() == INDEX_MODE_EPHEMERAL:
        return FlashRankReranker(
            cache_dir=Path(gettempdir()) / "agentic_rag_rerank"
        )
    return FlashRankReranker()


def _build_index(progress: Callable[[str], None] | None = None) -> IndexState:
    """Build the index without touching caches."""
    specs = load_manifest()
    if progress:
        progress(f"Loading {len(specs)} documents…")
    documents = load_documents(specs)

    if progress:
        progress("Chunking documents…")
    chunks = chunk_documents(documents)

    if progress:
        progress(f"Embedding {len(chunks)} chunks…")
    embeddings = get_embeddings().embed_documents([chunk.text for chunk in chunks])

    if progress:
        progress("Writing the vector store…")
    store = get_store()
    store.reset()
    store.add(chunks, embeddings)

    meta = IndexMeta(
        built_at=datetime.now(timezone.utc).isoformat(),
        document_count=len(specs),
        chunk_count=len(chunks),
        embedding_model=EMBEDDING_MODEL,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        source_hash=compute_source_hash(specs),
    )
    if get_index_mode() != INDEX_MODE_EPHEMERAL:
        save_index_meta(meta, path=INDEX_META_PATH)
    return IndexState(chunks=chunks, bm25=BM25Index(chunks), meta=meta)


def build_index(
    progress: Callable[[str], None] | None = None,
) -> IndexState:
    """Rebuild the index and return the new state."""
    state = _build_index(progress)
    clear_caches()
    if get_index_mode() == INDEX_MODE_EPHEMERAL:
        global _EPHEMERAL_STATE
        with _EPHEMERAL_LOCK:
            _EPHEMERAL_STATE = state
    return state


def index_is_stale(
    meta: IndexMeta,
    source_hash_fn: Callable[[], str] | None = None,
) -> bool:
    """Return True when the source or index settings changed."""
    if get_index_mode() == INDEX_MODE_EPHEMERAL:
        return False
    current_hash = source_hash_fn() if source_hash_fn else compute_source_hash(
        load_manifest()
    )
    return (
        meta.source_hash != current_hash
        or meta.embedding_model != EMBEDDING_MODEL
        or meta.chunk_size != DEFAULT_CHUNK_SIZE
        or meta.chunk_overlap != DEFAULT_CHUNK_OVERLAP
    )


def clear_caches() -> None:
    """Clear every cached accessor after an index rebuild."""
    global _EPHEMERAL_STATE
    get_embeddings.cache_clear()
    get_language_model.cache_clear()
    get_store.cache_clear()
    _load_persistent_index.cache_clear()
    get_reranker.cache_clear()
    with _EPHEMERAL_LOCK:
        _EPHEMERAL_STATE = None
