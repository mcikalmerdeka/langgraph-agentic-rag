"""Application paths, constants, manifest loading, and secret lookup."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

INDEX_MODE_ENV = "RAG_INDEX_MODE"
INDEX_MODE_PERSISTENT = "persistent"
INDEX_MODE_EPHEMERAL = "ephemeral"

DATA_DIR = PROJECT_ROOT / "data"
KB_DIR = DATA_DIR / "knowledge_base"
KB_MANIFEST_PATH = KB_DIR / "manifest.json"
VECTOR_DIR = PROJECT_ROOT / "vector_store"
CHROMA_DIR = VECTOR_DIR / ".chroma_db"
INDEX_META_PATH = VECTOR_DIR / "index_meta.json"
LOG_DIR = PROJECT_ROOT / "logs"
ASSETS_DIR = PROJECT_ROOT / "assets"
RERANK_CACHE_DIR = DATA_DIR / "rerank_cache"

CHROMA_COLLECTION = "orrery_kb_v1"
EMBEDDING_MODEL = "text-embedding-3-small"

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 6
DEFAULT_MAX_REWRITES = 2
DEFAULT_MAX_GENERATION_ATTEMPTS = 2
DEFAULT_MAX_WEB_RESULTS = 3
DEFAULT_RETRIEVAL_MODE = "Hybrid"
DEFAULT_RERANK = True

RRF_K = 60
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 20
RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
MAX_HISTORY_MESSAGES = 6


class ManifestError(ValueError):
    """Raised when the knowledge-base manifest is missing or malformed."""


@dataclass(frozen=True)
class KBDocumentSpec:
    """One declared document in the knowledge-base manifest."""

    id: str
    file: str
    title: str
    category: str
    summary: str


def load_manifest(path: Path | str = KB_MANIFEST_PATH) -> list[KBDocumentSpec]:
    """Load and validate the knowledge-base manifest."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise ManifestError(f"Knowledge-base manifest not found: {manifest_path}")

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Manifest is not valid JSON: {manifest_path}") from exc

    entries = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ManifestError("Manifest must contain a non-empty 'documents' list.")

    specs: list[KBDocumentSpec] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ManifestError(f"Document entry {index} must be an object.")
        missing = [
            field
            for field in ("id", "file", "title", "category", "summary")
            if not str(entry.get(field, "")).strip()
        ]
        if missing:
            raise ManifestError(
                f"Document entry {index} is missing: {', '.join(missing)}."
            )

        spec = KBDocumentSpec(
            id=str(entry["id"]).strip(),
            file=str(entry["file"]).strip(),
            title=str(entry["title"]).strip(),
            category=str(entry["category"]).strip(),
            summary=str(entry["summary"]).strip(),
        )
        if spec.id in seen_ids:
            raise ManifestError(f"Duplicate document id in manifest: {spec.id}")
        seen_ids.add(spec.id)

        document_path = manifest_path.parent / spec.file
        if document_path.suffix.lower() != ".md":
            raise ManifestError(
                f"Unsupported document extension for '{spec.file}'; expected .md."
            )
        if not document_path.exists():
            raise ManifestError(f"Document file not found: {document_path}")
        specs.append(spec)

    return specs


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, then Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        secret = st.secrets[name]
        return str(secret) if secret else None
    except Exception:  # noqa: BLE001 - secrets are optional outside the app
        return None


def get_api_key(env_name: str) -> str | None:
    """Return a provider API key without caching it at import time."""
    return get_secret(env_name)


def get_index_mode() -> str:
    """Return ``persistent`` (local default) or ``ephemeral`` (Cloud)."""
    configured = (get_secret(INDEX_MODE_ENV) or INDEX_MODE_PERSISTENT).strip().lower()
    if configured not in {INDEX_MODE_PERSISTENT, INDEX_MODE_EPHEMERAL}:
        logger.warning(
            "Unknown %s value %r; using %s.",
            INDEX_MODE_ENV,
            configured,
            INDEX_MODE_PERSISTENT,
        )
        return INDEX_MODE_PERSISTENT
    return configured
