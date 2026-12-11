"""Hybrid retrieval: BM25, reciprocal rank fusion, and optional reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .config import (
    CANDIDATE_MULTIPLIER,
    DEFAULT_MAX_REWRITES,
    DEFAULT_MAX_WEB_RESULTS,
    DEFAULT_RERANK,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    MIN_CANDIDATES,
    RERANK_CACHE_DIR,
    RERANK_MODEL,
    RRF_K,
)
from .documents import Chunk
from .store import IndexMeta, KnowledgeStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalConfig:
    """User-selected retrieval behavior."""

    mode: str = DEFAULT_RETRIEVAL_MODE
    rerank: bool = DEFAULT_RERANK
    top_k: int = DEFAULT_TOP_K
    max_rewrites: int = DEFAULT_MAX_REWRITES
    max_web_results: int = DEFAULT_MAX_WEB_RESULTS


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved chunk with dense, lexical, fused, and rerank scores."""

    chunk: Chunk
    similarity: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    """The final ranked hits and any fallback notes."""

    query: str
    hits: list[RetrievalHit]
    notes: list[str]
    mode: str
    reranked: bool


@dataclass(frozen=True)
class IndexState:
    """Everything needed to query one built index."""

    chunks: list[Chunk]
    bm25: "BM25Index"
    meta: IndexMeta


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Keyword index over the indexed chunks."""

    def __init__(self, chunks: Sequence[Chunk]):
        self._chunks = list(chunks)
        tokenized = [tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return positive-score chunk positions, best first."""
        if self._bm25 is None or not query.strip():
            return []

        scores = self._bm25.get_scores(tokenize(query))
        ranked = np.argsort(scores)[::-1]
        results: list[tuple[int, float]] = []
        for position in ranked:
            score = float(scores[position])
            if score <= 0:
                break
            results.append((int(position), score))
            if len(results) >= k:
                break
        return results


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], rrf_k: int = RRF_K
) -> dict[int, float]:
    """Fuse ranked position lists with Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def candidate_count(k: int, total: int) -> int:
    """Return how many candidates to fetch before fusion/reranking."""
    if total <= 0:
        return 0
    return min(max(k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES), total)


class FlashRankReranker:
    """Lazy ONNX cross-encoder reranker."""

    def __init__(
        self,
        model_name: str = RERANK_MODEL,
        cache_dir: Path | str | None = None,
    ):
        self._model_name = model_name
        self._cache_dir = Path(cache_dir) if cache_dir else RERANK_CACHE_DIR
        self._ranker = None

    def _load(self):
        if self._ranker is None:
            from flashrank import Ranker

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
            )
        return self._ranker

    def rerank(
        self, query: str, hits: Sequence[RetrievalHit], top_k: int
    ) -> list[RetrievalHit]:
        """Reorder candidate hits by cross-encoder relevance."""
        if len(hits) < 2:
            return list(hits[:top_k])

        from flashrank import RerankRequest

        passages = [
            {"id": position, "text": hit.chunk.text}
            for position, hit in enumerate(hits)
        ]
        results = self._load().rerank(RerankRequest(query=query, passages=passages))

        reranked: list[RetrievalHit] = []
        for result in results:
            position = int(result["id"])
            reranked.append(
                replace(hits[position], rerank_score=float(result["score"]))
            )
        return reranked[:top_k]


def _dense_positions(
    dense_hits: Sequence[tuple[Chunk, float]],
    positions: dict[str, int],
) -> tuple[list[RetrievalHit], list[int]]:
    hits: list[RetrievalHit] = []
    order: list[int] = []
    for rank, (chunk, similarity) in enumerate(dense_hits, start=1):
        position = positions.get(chunk.id)
        if position is None:
            continue
        order.append(position)
        hits.append(
            RetrievalHit(
                chunk=chunk,
                similarity=similarity,
                dense_rank=rank,
                fused_score=similarity,
            )
        )
    return hits, order


def retrieve(
    query: str,
    query_embedding: Sequence[float],
    store: KnowledgeStore,
    index: IndexState,
    config: RetrievalConfig,
    reranker: FlashRankReranker | None = None,
) -> RetrievalResult:
    """Retrieve, fuse, and optionally rerank candidates."""
    if config.mode not in {"Hybrid", "Dense"}:
        raise ValueError(f"Unknown retrieval mode: {config.mode}")

    total = len(index.chunks)
    if total == 0:
        return RetrievalResult(query, [], ["No chunks are indexed."], config.mode, False)

    limit = candidate_count(config.top_k, total)
    positions = {chunk.id: position for position, chunk in enumerate(index.chunks)}
    dense_hits, dense_order = _dense_positions(store.query(query_embedding, limit), positions)
    notes: list[str] = []

    if config.mode == "Dense" or index.bm25 is None:
        if config.mode == "Hybrid" and index.bm25 is None:
            notes.append("Keyword index unavailable; using dense results only.")
        ordered = [
            replace(hit, dense_rank=rank, fused_score=hit.similarity)
            for rank, hit in enumerate(dense_hits, start=1)
        ]
    else:
        lexical_pairs = index.bm25.search(query, limit)
        lexical_order = [position for position, _ in lexical_pairs]
        lexical_ranks = {
            position: rank for rank, position in enumerate(lexical_order, start=1)
        }
        if not lexical_order:
            notes.append("No keyword matches; using dense results only.")

        fused = reciprocal_rank_fusion([dense_order, lexical_order])
        by_position = {
            positions[hit.chunk.id]: hit
            for hit in dense_hits
            if hit.chunk.id in positions
        }
        for position in lexical_order:
            if position not in by_position:
                by_position[position] = RetrievalHit(
                    chunk=index.chunks[position],
                    similarity=0.0,
                    lexical_rank=lexical_ranks[position],
                    fused_score=fused.get(position, 0.0),
                )
        ordered = [
            replace(
                hit,
                lexical_rank=lexical_ranks.get(position),
                fused_score=fused.get(position, 0.0),
            )
            for position, hit in by_position.items()
        ]
        ordered.sort(
            key=lambda hit: (hit.fused_score, hit.similarity, -positions[hit.chunk.id]),
            reverse=True,
        )

    reranked = False
    if config.rerank:
        if reranker is None:
            notes.append("Reranker unavailable; showing fused ranking.")
        elif len(ordered) >= 2:
            try:
                ordered = reranker.rerank(query, ordered, config.top_k)
                reranked = True
            except Exception:  # noqa: BLE001 - retrieval must degrade gracefully
                logger.exception("Reranking failed; using fused order")
                notes.append("Reranker unavailable; showing fused ranking.")

    return RetrievalResult(
        query=query,
        hits=list(ordered[: config.top_k]),
        notes=notes,
        mode=config.mode,
        reranked=reranked,
    )
