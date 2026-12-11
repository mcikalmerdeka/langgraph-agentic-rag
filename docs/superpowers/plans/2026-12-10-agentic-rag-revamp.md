# Agentic RAG Workbench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the old Gradio app with a Streamlit Agentic RAG Workbench that plans, retrieves, grades, rewrites, falls back to web search, generates, and verifies answers over a synthetic Orrery Labs knowledge base, with every step visible in a live trace.

**Architecture:** A Streamlit entrypoint dispatches three pages (`Ask`, `Knowledge base`, `Workflow`) while a Streamlit-free `agentic_rag` package owns the LangGraph workflow, retrieval, ingestion, and trace event model. The graph streams node updates plus custom trace events; the UI renders them as a run timeline and stores each turn's trace with the chat message.

**Tech Stack:** Python 3.14, Streamlit 1.68, LangGraph 1.0.7, LangChain Core/OpenAI/Chroma/Tavily, Chroma 1.4, BM25 (`rank-bm25`), FlashRank, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-10-agentic-rag-revamp-design.md`

## Global Constraints

- Python `>=3.14`; Streamlit `>=1.68.0`.
- LLM: `gpt-6-luna` only, label `GPT-6 Luna`; effort `None`, `Low`, `Medium`, `High`; default `Low`; no `temperature`; no Claude models.
- Embeddings: OpenAI `text-embedding-3-small`; no local embedding model.
- Chroma collection `orrery_kb_v1`; chunk size `900`; overlap `150`; RRF `k=60`; default top-k `6`; rerank default on.
- No custom CSS or `st.html` styling for colors/fonts/backgrounds; theme via `.streamlit/config.toml`.
- `reference_revamp_3/`, `prompt.md`, and `.env` are untouched.
- Secrets come from environment first, then Streamlit secrets; never log values.
- Index metadata timestamps use `datetime.now(timezone.utc).isoformat()`.
- The human owner commits. Plan steps stage changes with `git add`; do not create commits.
- Existing `src/`, `main.py`, and `requirements.txt` are removed only in Task 14, after the new app works.

## Review Focus

These are the failure modes most likely to bite a user; each has a test in the owning task.

1. **Missing or stale index** — asking a question must show a build callout/stale warning and must not call the LLM. Pinned in Tasks 11 and 12.
2. **Missing OpenAI key** — model construction raises `MissingAPIKeyError`; UI shows setup guidance, not a traceback, and keeps history. Pinned in Tasks 1 and 13.
3. **Missing or failing Tavily** — web search returns a warning trace; the turn completes with KB evidence or a refusal. Pinned in Task 6.
4. **Grader/verifier structured-output failure** — grading keeps documents and warns; verification marks the answer unverified and ends without looping. Pinned in Tasks 6 and 7.
5. **Reranker download/run failure** — retrieval falls back to the fused order with a visible note. Pinned in Task 4.

---

## Task 1: Project foundation — dependencies, config, models, prompts, theme

**Files:**
- Modify: `pyproject.toml`
- Create: `agentic_rag/__init__.py`
- Create: `agentic_rag/config.py`
- Create: `agentic_rag/models.py`
- Create: `agentic_rag/prompts.py`
- Create: `.streamlit/config.toml`
- Create: `tests/conftest.py`
- Test: `tests/test_config.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces: `config.PROJECT_ROOT`, `DATA_DIR`, `KB_DIR`, `KB_MANIFEST_PATH`, `VECTOR_DIR`, `CHROMA_DIR`, `INDEX_META_PATH`, `LOG_DIR`, `ASSETS_DIR`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`, `DEFAULT_TOP_K`, `DEFAULT_MAX_REWRITES`, `DEFAULT_MAX_GENERATION_ATTEMPTS`, `DEFAULT_MAX_WEB_RESULTS`, `DEFAULT_RETRIEVAL_MODE`, `DEFAULT_RERANK`, `RRF_K`, `CANDIDATE_MULTIPLIER`, `MIN_CANDIDATES`, `RERANK_MODEL`, `MAX_HISTORY_MESSAGES`, `KBDocumentSpec`, `ManifestError`, `load_manifest(path=KB_MANIFEST_PATH) -> list[KBDocumentSpec]`, `get_secret(name: str) -> str | None`, `get_api_key(env_name: str) -> str | None`.
- Produces: `models.MODEL_ID`, `MODEL_LABEL`, `EFFORT_LEVELS`, `DEFAULT_EFFORT`, `ROUTER_EFFORT`, `GRADER_EFFORT`, `CONDENSE_EFFORT`, `VERIFY_EFFORT`, `REWRITE_EFFORT`, `LLM_MAX_COMPLETION_TOKENS`, `MissingAPIKeyError`, `build_language_model(effort_label: str) -> BaseChatModel`, `build_embeddings() -> OpenAIEmbeddings`.
- Produces: `prompts.KB_SCOPE`, `ROUTER_SYSTEM`, `GRADE_SYSTEM`, `REWRITE_SYSTEM`, `CONDENSE_SYSTEM`, `GENERATE_SYSTEM`, `VERIFY_SYSTEM`, `DIRECT_SYSTEM`, `DOCUMENT_ONLY_INSTRUCTIONS`, `EXAMPLE_QUESTIONS` (dict of four lists).

- [ ] **Step 1: Replace `pyproject.toml` with the lean dependency set**

Dependencies: `streamlit>=1.68.0`, `langchain-core>=1.2.8`, `langchain-openai>=1.1.7`, `langchain-chroma>=1.1.0`, `langchain-tavily>=0.2.17`, `langgraph>=1.0.7`, `langchain-text-splitters>=1.1.0`, `python-dotenv>=1.2.1`, `tiktoken>=0.12.0`, `rank-bm25>=0.2.2`, `flashrank>=0.2.10`. Dev group: `pytest>=9.0.2`, `ruff>=0.17.6`. Add `[tool.pytest.ini_options]` with `pythonpath = ["."]`, `testpaths = ["tests"]`; `[tool.ruff]` line length 100, target `py314`, `extend-exclude = [".agents", "reference_revamp_3"]`; lint select `["E4", "E7", "E9", "F", "I"]`.

- [ ] **Step 2: Run `uv sync` and verify the new packages import**

Run: `uv sync`
Run: `uv run python -c "import streamlit, rank_bm25, flashrank; print(streamlit.__version__)"`
Expected: `1.68.0` or newer, no import error.

- [ ] **Step 3: Write the failing config tests**

```python
def test_get_secret_prefers_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-value")
    assert get_secret("OPENAI_API_KEY") == "env-value"

def test_get_api_key_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_api_key("OPENAI_API_KEY") is None

def test_project_paths_live_under_root():
    assert KB_DIR.is_relative_to(PROJECT_ROOT)
    assert CHROMA_DIR.is_relative_to(VECTOR_DIR)
```

- [ ] **Step 4: Run the config tests to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.config`.

- [ ] **Step 5: Implement `agentic_rag/config.py`**

Define the constants above. `KBDocumentSpec` is a frozen dataclass with `id`, `file`, `title`, `category`, `summary`. `ManifestError(ValueError)` carries actionable messages. `load_manifest` reads JSON, requires a `documents` list, validates required fields, unique IDs, existing files under `KB_DIR`, and `.md` extensions. `get_secret` checks `os.getenv` first, then `st.secrets[name]` inside a broad `except Exception`, returning `None` rather than raising. `get_api_key` delegates to `get_secret`.

- [ ] **Step 6: Write the failing model tests**

```python
def test_build_language_model_rejects_unknown_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="Unsupported effort"):
        build_language_model("Extreme")

def test_build_language_model_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        build_language_model("Low")

def test_build_language_model_uses_gpt_6_luna_and_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = build_language_model("High")
    assert model.model_name == "gpt-6-luna"
    assert model.reasoning_effort == "high"
```

- [ ] **Step 7: Run the model tests to verify they fail**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.models`.

- [ ] **Step 8: Implement `agentic_rag/models.py` and `agentic_rag/prompts.py`**

`build_language_model` validates the effort label, gets `OPENAI_API_KEY`, and returns `ChatOpenAI(model=MODEL_ID, api_key=key, max_completion_tokens=LLM_MAX_COMPLETION_TOKENS, reasoning_effort=effort_label.lower())`. `build_embeddings` returns `OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=key)`. `prompts.py` contains the text constants and the four example lists from the spec.

- [ ] **Step 9: Write the theme file**

`.streamlit/config.toml` with `[theme]`, `[theme.light]`, `[theme.dark]`, and sidebar variants using the Orrery palette and fonts from the spec. Include `[server] maxUploadSize = 50` and `[browser] gatherUsageStats = false`.

- [ ] **Step 10: Add the test key fixture**

`tests/conftest.py` with an autouse fixture that sets `OPENAI_API_KEY=test-key` and `TAVILY_API_KEY=test-key` with `monkeypatch.setenv` so view tests never hit the missing-key path accidentally. Tests that need a missing key call `monkeypatch.delenv` themselves.

- [ ] **Step 11: Run tests and stage**

Run: `uv run pytest tests/test_config.py tests/test_models.py -v`
Expected: PASS.
Run: `git add pyproject.toml uv.lock agentic_rag/__init__.py agentic_rag/config.py agentic_rag/models.py agentic_rag/prompts.py .streamlit/config.toml tests/conftest.py tests/test_config.py tests/test_models.py`

---

## Task 2: Orrery Labs knowledge base — documents, manifest, loader, chunker

**Files:**
- Create: `data/knowledge_base/manifest.json`
- Create: `data/knowledge_base/00_company_handbook.md`
- Create: `data/knowledge_base/01_atlas_platform.md`
- Create: `data/knowledge_base/02_beacon_operations.md`
- Create: `data/knowledge_base/03_cinder_architecture.md`
- Create: `data/knowledge_base/04_security_and_privacy.md`
- Create: `data/knowledge_base/05_onboarding_guide.md`
- Create: `data/knowledge_base/06_atlas_4_2_release_notes.md`
- Create: `data/knowledge_base/07_kestrel_postmortem.md`
- Create: `agentic_rag/documents.py`
- Modify: `agentic_rag/prompts.py` (add `ContextBundle`, `build_context`)
- Test: `tests/test_documents.py`

**Interfaces:**
- Consumes: `KBDocumentSpec`, `load_manifest`, `KB_DIR`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`.
- Produces: `LoadedDocument(spec, text, sections)`, `Chunk(id, text, metadata)`, `load_document(spec, base_dir=KB_DIR) -> LoadedDocument`, `load_documents(specs, base_dir=KB_DIR) -> list[LoadedDocument]`, `chunk_documents(docs, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP) -> list[Chunk]`, `compute_source_hash(specs, base_dir=KB_DIR) -> str`, `ContextBundle(text, sources)`, `build_context(chunks: Sequence[Chunk]) -> ContextBundle`.

- [ ] **Step 1: Write the manifest and eight documents**

Use the titles, categories, and facts in the spec. Every document starts with `# <title>` and has at least four `##` sections. Include concrete, checkable facts: recharge leave 15 days expiring Dec 31; CFO approval above $50,000; Cinder owned by Platform Data with primary on-call `data-oncall@orrery.example`; Atlas 4.2 deprecates the legacy REST connector on 2026-06-30; Sev-1 bridge opens within 10 minutes; Kestrel root cause is connection-pool exhaustion after a retry storm; production access requires a completed access review and a buddy; Atlas tiers Starter/Growth/Enterprise with overage rates. Use `orrery.example` for all addresses. Label the corpus synthetic in the handbook introduction.

- [ ] **Step 2: Write the failing document tests**

```python
def test_manifest_loads_eight_documents():
    specs = load_manifest()
    assert len(specs) == 8
    assert {spec.id for spec in specs} == {
        "handbook", "atlas", "beacon", "cinder",
        "security", "onboarding", "atlas42", "kestrel",
    }

def test_manifest_rejects_duplicate_ids(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": [
        {"id": "a", "file": "a.md", "title": "A", "category": "X", "summary": "S"},
        {"id": "a", "file": "b.md", "title": "B", "category": "X", "summary": "S"},
    ]}), encoding="utf-8")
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

def test_source_hash_changes_when_document_changes(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## One\n\nAlpha\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": [
        {"id": "a", "file": "a.md", "title": "A", "category": "X", "summary": "S"}
    ]}), encoding="utf-8")
    specs = load_manifest(manifest)
    before = compute_source_hash(specs, base_dir=tmp_path)
    (tmp_path / "a.md").write_text("# A\n\n## One\n\nBeta\n", encoding="utf-8")
    after = compute_source_hash(specs, base_dir=tmp_path)
    assert before != after
```

- [ ] **Step 3: Run the document tests to verify they fail**

Run: `uv run pytest tests/test_documents.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.documents`.

- [ ] **Step 4: Implement `agentic_rag/documents.py`**

Read each file as UTF-8. Strip the leading `#` title. Split on lines beginning with `## `; the intro before the first H2 becomes section `Overview`. Use `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""])` per section. Build chunk IDs `f"{spec.id}:{section_index}:{index_in_section}"`; assign global `chunk_index` and `total_chunks` after all chunks are created. Metadata keys: `chunk_id`, `doc_id`, `title`, `filename`, `category`, `section`, `section_index`, `chunk_index`, `doc_chunk_index`, `total_chunks`, `source="knowledge_base"`. `compute_source_hash` hashes the manifest bytes plus each file's bytes in manifest order.

- [ ] **Step 5: Add `ContextBundle` and `build_context` to `prompts.py`**

`build_context` iterates chunks, assigns `K1..Kn` for `source == "knowledge_base"` and `W1..Wn` for `source == "web"`, and returns a context string with a header per block plus a source dict per chunk containing `label`, `kind`, `title`, `location`, `url`, `snippet`, `score`, `rank`. Knowledge-base location is `section · chunk x/y`; web location is the URL. Test with a small chunk list in `tests/test_documents.py`.

- [ ] **Step 6: Run the document tests and stage**

Run: `uv run pytest tests/test_documents.py -v`
Expected: PASS (all document, chunk, hash, and context tests).
Run: `git add data/knowledge_base agentic_rag/documents.py agentic_rag/prompts.py tests/test_documents.py`

---

## Task 3: Persistent Chroma store and index metadata

**Files:**
- Create: `agentic_rag/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `Chunk`, `CHROMA_DIR`, `CHROMA_COLLECTION`, `INDEX_META_PATH`, `EMBEDDING_MODEL`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP`.
- Produces: `IndexMeta(built_at, document_count, chunk_count, embedding_model, chunk_size, chunk_overlap, source_hash)`, `load_index_meta(path=INDEX_META_PATH) -> IndexMeta | None`, `save_index_meta(meta, path=INDEX_META_PATH) -> None`, `KnowledgeStore(persist_dir=CHROMA_DIR, collection_name=CHROMA_COLLECTION, client=None)`, `.count`, `.reset()`, `.add(chunks, embeddings)`, `.all_chunks()`, `.query(query_embedding, k) -> list[tuple[Chunk, float]]`.

- [ ] **Step 1: Write the failing store tests**

```python
def test_store_add_query_and_reset():
    client = chromadb.EphemeralClient()
    store = KnowledgeStore(client=client, collection_name="test_store")
    chunks = [
        Chunk(id="a", text="alpha", metadata={"doc_id": "d", "chunk_id": "a"}),
        Chunk(id="b", text="beta", metadata={"doc_id": "d", "chunk_id": "b"}),
    ]
    store.add(chunks, [[1.0, 0.0], [0.0, 1.0]])
    assert store.count() == 2
    hits = store.query([1.0, 0.0], 1)
    assert hits[0][0].id == "a"
    assert hits[0][1] > 0.9
    store.reset()
    assert store.count() == 0

def test_index_meta_round_trip(tmp_path):
    meta = IndexMeta("2026-12-10T00:00:00+00:00", 8, 40, "text-embedding-3-small", 900, 150, "abc")
    path = tmp_path / "index_meta.json"
    save_index_meta(meta, path)
    assert load_index_meta(path) == meta
```

- [ ] **Step 2: Run the store tests to verify they fail**

Run: `uv run pytest tests/test_store.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.store`.

- [ ] **Step 3: Implement `agentic_rag/store.py`**

Use `chromadb.PersistentClient(path=str(persist_dir))` unless a client is injected. Create the collection with `metadata={"hnsw:space": "cosine"}`. `add` validates that embeddings match chunk count, sanitizes metadata to `str/int/float/bool` (non-scalars become `str`), and uses vector IDs as Chroma IDs. `query` returns similarity `max(0, min(1, 1 - distance))`. `all_chunks` uses `collection.get(include=["documents", "metadatas"])` and reconstructs `Chunk` objects in stored order. `reset` deletes and recreates the collection. `load_index_meta` returns `None` for a missing file and raises `ValueError` for malformed JSON.

- [ ] **Step 4: Run the store tests and stage**

Run: `uv run pytest tests/test_store.py -v`
Expected: PASS.
Run: `git add agentic_rag/store.py tests/test_store.py`

---

## Task 4: Hybrid retrieval and cached services

**Files:**
- Create: `agentic_rag/retrieval.py`
- Create: `agentic_rag/services.py`
- Test: `tests/test_retrieval.py`
- Test: `tests/test_services.py`

**Interfaces:**
- Consumes: `Chunk`, `IndexMeta`, `KnowledgeStore`, `RRF_K`, `CANDIDATE_MULTIPLIER`, `MIN_CANDIDATES`, `RERANK_MODEL`, `DEFAULT_TOP_K`, `DEFAULT_RETRIEVAL_MODE`, `DEFAULT_RERANK`, `documents.load_documents`, `documents.chunk_documents`, `documents.compute_source_hash`, `config.load_manifest`.
- Produces: `RetrievalConfig(mode="Hybrid", rerank=True, top_k=6, max_rewrites=2, max_web_results=3)`, `IndexState(chunks, bm25, meta)`, `RetrievalHit(chunk, similarity, dense_rank, lexical_rank, fused_score, rerank_score)`, `RetrievalResult(query, hits, notes, mode, reranked)`, `tokenize(text) -> list[str]`, `BM25Index(chunks)`, `.search(query, k) -> list[tuple[int, float]]`, `reciprocal_rank_fusion(rankings, rrf_k=RRF_K) -> dict[int, float]`, `candidate_count(k, total) -> int`, `FlashRankReranker(model_name=RERANK_MODEL)`, `.rerank(query, hits, top_k) -> list[RetrievalHit]`, `retrieve(query, query_embedding, store, index, config, reranker=None) -> RetrievalResult`.
- Produces in `services`: `get_embeddings() -> OpenAIEmbeddings`, `get_language_model(effort: str) -> BaseChatModel`, `get_store() -> KnowledgeStore`, `get_index_state() -> IndexState | None`, `get_reranker() -> FlashRankReranker`, `build_index(progress=None) -> IndexState`, `index_is_stale(meta, source_hash_fn=None) -> bool`, `clear_caches() -> None`.

- [ ] **Step 1: Write the failing retrieval tests**

```python
def test_bm25_ranks_keyword_match_first():
    chunks = [
        Chunk(id="a", text="recharge leave expires in December", metadata={}),
        Chunk(id="b", text="atlas connector pricing", metadata={}),
    ]
    index = BM25Index(chunks)
    results = index.search("recharge leave", 1)
    assert results[0][0] == 0

def test_rrf_fuses_rankings():
    scores = reciprocal_rank_fusion([[1, 2], [2, 1]], rrf_k=60)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)

def test_candidate_count_caps_at_total():
    assert candidate_count(6, 10) == 10
    assert candidate_count(6, 100) == 24

def test_retrieve_hybrid_returns_fused_hits():
    # Fake dense store returns chunk a at 0.9 and chunk b at 0.8;
    # BM25 ranks b first because the query matches its text.
    # Assert both hits are returned, deduplicated, and ordered by RRF.
    ...

def test_retrieve_falls_back_when_reranker_fails():
    class BrokenReranker:
        def rerank(self, query, hits, top_k):
            raise RuntimeError("model download failed")
    result = retrieve(..., config=RetrievalConfig(mode="Dense", rerank=True), reranker=BrokenReranker())
    assert result.hits
    assert any("Reranker unavailable" in note for note in result.notes)
```

- [ ] **Step 2: Run the retrieval tests to verify they fail**

Run: `uv run pytest tests/test_retrieval.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.retrieval`.

- [ ] **Step 3: Implement `agentic_rag/retrieval.py`**

Tokenize with `re.findall(r"[a-z0-9]+", text.lower())`. `BM25Index` skips an all-empty corpus and returns only positive scores. `retrieve` fetches `candidate_count` dense hits, maps chunk IDs to positions, adds lexical-only hits, fuses with RRF, sorts by `(fused_score, similarity, -position)`, then reranks if configured. Catch every reranker exception, log it, and append `"Reranker unavailable; showing fused ranking."` to notes. `IndexState` is constructed by services, not by this module.

- [ ] **Step 4: Write the failing services tests**

```python
def test_index_is_stale_when_source_hash_differs(tmp_path):
    meta = IndexMeta("now", 8, 40, "text-embedding-3-small", 900, 150, "old")
    assert services.index_is_stale(meta, source_hash_fn=lambda: "new") is True

def test_index_is_fresh_when_hash_and_settings_match(tmp_path):
    meta = IndexMeta("now", 8, 40, "text-embedding-3-small", 900, 150, "same")
    assert services.index_is_stale(meta, source_hash_fn=lambda: "same") is False
```

- [ ] **Step 5: Run the services tests to verify they fail**

Run: `uv run pytest tests/test_services.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.services`.

- [ ] **Step 6: Implement `agentic_rag/services.py`**

Use `functools.lru_cache` on the accessors. `get_index_state` returns `None` when metadata or collection is missing, otherwise loads all chunks, builds `BM25Index`, and returns `IndexState`. `build_index` loads the manifest and documents, chunks them, embeds with `get_embeddings().embed_documents`, resets the store, adds the chunks, saves `IndexMeta`, calls `clear_caches()`, and returns the new `IndexState`. `index_is_stale` compares `source_hash`, `embedding_model`, `chunk_size`, and `chunk_overlap`; accept an optional `source_hash_fn` for tests. `clear_caches` clears every lru-cached accessor.

- [ ] **Step 7: Run the retrieval and services tests and stage**

Run: `uv run pytest tests/test_retrieval.py tests/test_services.py -v`
Expected: PASS.
Run: `git add agentic_rag/retrieval.py agentic_rag/services.py tests/test_retrieval.py tests/test_services.py`

---

## Task 5: Trace model, agent state, prepare and route nodes

**Files:**
- Create: `agentic_rag/state.py`
- Create: `agentic_rag/trace.py`
- Create: `agentic_rag/nodes.py` (first half: prepare, route, helpers)
- Test: `tests/fakes.py`
- Test: `tests/test_trace.py`
- Test: `tests/test_nodes_prepare_route.py`

**Interfaces:**
- Consumes: `services.get_language_model`, `CONDENSE_EFFORT`, `ROUTER_EFFORT`, `MAX_HISTORY_MESSAGES`, `KB_SCOPE`.
- Produces: `AgentState` TypedDict with the fields from the spec and no list reducers.
- Produces: `trace.NODE_TITLES`, `NODE_ICONS`, `STATUS_LABELS`, `step_event(step_id, node, status, summary, detail="", data=None, iteration=0, elapsed_ms=None) -> dict`, `emit(event) -> None`, `merge_event(steps, event) -> None`, `steps_list(steps) -> list[dict]`, `RunSummary(...)`, `summarize(steps, captured, elapsed_ms) -> RunSummary`.
- Produces: `nodes._response_text(response) -> str`, `nodes._invoke_structured(model, schema, messages)`, `nodes.prepare_node(state) -> dict`, `nodes.route_node(state) -> dict`, schemas `RouteDecision(route, reason)`, `CondensedQuestion(question)`.

- [ ] **Step 1: Write `tests/fakes.py`**

```python
class FakeResponse:
    def __init__(self, content="", usage=None):
        self.content = content
        self.text = content
        self.usage_metadata = usage or {}

class FakeStructured:
    def __init__(self, result): self.result = result
    def invoke(self, messages): return self.result

class FakeModel:
    def __init__(self, text="", structured=None):
        self.text = text
        self.structured = structured
        self.calls = []
    def invoke(self, messages):
        self.calls.append(messages)
        return FakeResponse(self.text)
    def with_structured_output(self, schema):
        return FakeStructured(self.structured)
```

- [ ] **Step 2: Write the failing trace tests**

```python
def test_merge_event_updates_step_in_place():
    steps = {}
    merge_event(steps, step_event("retrieve-0", "retrieve", "running", "Searching"))
    merge_event(steps, step_event("retrieve-0", "retrieve", "complete", "6 chunks", elapsed_ms=120))
    assert len(steps) == 1
    assert steps["retrieve-0"]["status"] == "complete"
    assert steps["retrieve-0"]["elapsed_ms"] == 120

def test_summary_counts_rewrites_and_web_usage():
    steps = {}
    for event in [
        step_event("route", "route", "complete", "Knowledge base"),
        step_event("rewrite-1", "rewrite", "complete", "Rewritten"),
        step_event("web-search", "web_search", "complete", "3 results"),
        step_event("verify-1", "verify", "complete", "Grounded"),
    ]:
        merge_event(steps, event)
    summary = summarize(steps, {"route": "both", "web_search_used": True, "grounded": True, "useful": True}, 900)
    assert summary.loops == 1
    assert summary.web_used is True
    assert summary.grounded is True
```

- [ ] **Step 3: Run the trace tests to verify they fail**

Run: `uv run pytest tests/test_trace.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.trace`.

- [ ] **Step 4: Implement `agentic_rag/trace.py` and `agentic_rag/state.py`**

`step_event` returns a dict with `type="step"`, `id`, `node`, `title`, `status`, `summary`, `detail`, `data`, `iteration`, `elapsed_ms`, `order` (assigned by `merge_event` on first sight). `emit` calls `langgraph.config.get_stream_writer()` and swallows only writer-unavailable errors. `summarize` counts `rewrite` steps as loops and reads `route`, `route_reason`, `web_search_used`, `grounded`, `useful`, `verification_reason`, `question` from captured updates. `AgentState` mirrors the spec exactly.

- [ ] **Step 5: Write the failing prepare/route node tests**

```python
def test_prepare_without_history_keeps_question(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: FakeModel())
    result = nodes.prepare_node({"question": "What is Atlas?", "history": []})
    assert result["question"] == "What is Atlas?"

def test_prepare_with_history_rewrites_question(monkeypatch):
    model = FakeModel(structured=CondensedQuestion(question="What are Atlas connectors?"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.prepare_node({
        "question": "What about its connectors?",
        "history": [{"role": "user", "content": "Explain Atlas"}],
    })
    assert result["question"] == "What are Atlas connectors?"

def test_route_downgrades_web_when_disabled(monkeypatch):
    model = FakeModel(structured=RouteDecision(route="web_search", reason="current"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.route_node({"question": "weather", "web_search_enabled": False})
    assert result["route"] == "knowledge_base"
    assert "web" in result["route_reason"].lower()
```

- [ ] **Step 6: Run the node tests to verify they fail**

Run: `uv run pytest tests/test_nodes_prepare_route.py -v`
Expected: FAIL with missing `prepare_node`/`route_node`.

- [ ] **Step 7: Implement prepare and route in `agentic_rag/nodes.py`**

`prepare_node` passes through when `history` is empty; otherwise builds LangChain messages from the last `MAX_HISTORY_MESSAGES` turns and asks the condense model for a standalone question via `_invoke_structured`. On any model error, return the original question with a warning trace. `route_node` asks the router model; on error, default to `knowledge_base` with a warning trace. If `web_search_enabled` is false and the route is `web_search` or `both`, downgrade to `knowledge_base` and append `"Web fallback is disabled."` to the reason. Both nodes emit start/complete trace events with `time.perf_counter()`.

- [ ] **Step 8: Run the tests and stage**

Run: `uv run pytest tests/test_trace.py tests/test_nodes_prepare_route.py -v`
Expected: PASS.
Run: `git add agentic_rag/state.py agentic_rag/trace.py agentic_rag/nodes.py tests/fakes.py tests/test_trace.py tests/test_nodes_prepare_route.py`

---

## Task 6: Retrieve, grade, rewrite, and web-search nodes

**Files:**
- Modify: `agentic_rag/nodes.py`
- Test: `tests/test_nodes_retrieval.py`

**Interfaces:**
- Consumes: `services.get_embeddings`, `services.get_store`, `services.get_index_state`, `services.get_reranker`, `retrieval.retrieve`, `RetrievalConfig`, `TavilySearch`, `GRADER_EFFORT`, `REWRITE_EFFORT`.
- Produces: `nodes.retrieve_node`, `nodes.grade_node`, `nodes.rewrite_node`, `nodes.web_search_node`; schemas `GradeBatch(relevant_indices, reason)`, `RewrittenQuestion(question)`; helper `nodes._normalize_web_results(results) -> list[Chunk]`.

- [ ] **Step 1: Write the failing retrieval-node tests**

```python
def test_retrieve_node_returns_documents(monkeypatch):
    monkeypatch.setattr(nodes, "get_index_state", lambda: fake_index_state())
    monkeypatch.setattr(nodes, "get_store", lambda: fake_store())
    monkeypatch.setattr(nodes, "get_embeddings", lambda: FakeEmbeddings())
    result = nodes.retrieve_node({"question": "recharge leave", "top_k": 2, "retrieval_mode": "Dense", "rerank": False})
    assert result["documents"]
    assert result["documents"][0].metadata["doc_id"] == "handbook"

def test_grade_node_keeps_relevant_documents(monkeypatch):
    model = FakeModel(structured=GradeBatch(relevant_indices=[1], reason="one relevant"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.grade_node({"question": "q", "documents": two_chunks()})
    assert [chunk.id for chunk in result["relevant_documents"]] == ["a"]

def test_grade_node_falls_back_to_all_on_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())
    result = nodes.grade_node({"question": "q", "documents": two_chunks()})
    assert len(result["relevant_documents"]) == 2
    assert "Grader unavailable" in result["verification_reason"]

def test_rewrite_node_increments_and_updates_question(monkeypatch):
    model = FakeModel(structured=RewrittenQuestion(question="better query"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.rewrite_node({"question": "q", "rewrite_count": 0})
    assert result["question"] == "better query"
    assert result["rewrite_count"] == 1

def test_web_search_node_normalizes_results(monkeypatch):
    class FakeTavily:
        def __init__(self, **kwargs): pass
        def invoke(self, payload):
            return {"results": [{"title": "T", "url": "https://x", "content": "body", "score": 0.7}]}
    monkeypatch.setattr(nodes, "TavilySearch", FakeTavily)
    monkeypatch.setattr(nodes, "get_api_key", lambda name: "test-key")
    result = nodes.web_search_node({"question": "q", "max_web_results": 1})
    assert result["web_documents"][0].metadata["source"] == "web"
    assert result["web_search_used"] is True

def test_web_search_node_missing_key_returns_warning(monkeypatch):
    monkeypatch.setattr(nodes, "get_api_key", lambda name: None)
    result = nodes.web_search_node({"question": "q", "max_web_results": 1})
    assert result["web_documents"] == []
    assert "TAVILY_API_KEY" in result["verification_reason"]
```

- [ ] **Step 2: Run the retrieval-node tests to verify they fail**

Run: `uv run pytest tests/test_nodes_retrieval.py -v`
Expected: FAIL with missing node functions.

- [ ] **Step 3: Implement the four nodes**

`retrieve_node` gets the index, store, embeddings, and reranker; builds `RetrievalConfig` from state with defaults; embeds the query; calls `retrieve`; emits a trace with the top hits; returns `documents`. If the index is missing, return `documents=[]` with a warning trace. `grade_node` batches numbered chunks into one prompt, calls the grader with `GRADER_EFFORT`, maps 1-based indices back to chunks, and returns `relevant_documents` plus a trace containing per-chunk verdicts. On grader failure, keep all documents and add `verification_reason="Grader unavailable; kept all retrieved chunks."`. `rewrite_node` asks for a rewritten query with `REWRITE_EFFORT`, increments `rewrite_count`, and emits old/new queries; on failure, keep the question and increment. `web_search_node` returns `[]` with a trace error when `TAVILY_API_KEY` is missing; otherwise calls `TavilySearch(max_results=..., api_key=key)` and normalizes each result into a `Chunk` with `source="web"`, `title`, `url`, `snippet`, and a stable `web:<sha1>` ID. Catch all Tavily exceptions and return a warning trace.

- [ ] **Step 4: Run the tests and stage**

Run: `uv run pytest tests/test_nodes_retrieval.py -v`
Expected: PASS.
Run: `git add agentic_rag/nodes.py tests/test_nodes_retrieval.py`

---

## Task 7: Generate, verify, direct nodes, graph wiring, and decisions

**Files:**
- Modify: `agentic_rag/nodes.py`
- Create: `agentic_rag/graph.py`
- Test: `tests/test_nodes_generate_verify.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `build_context`, `GENERATE_SYSTEM`, `VERIFY_SYSTEM`, `DIRECT_SYSTEM`, `DOCUMENT_ONLY_INSTRUCTIONS`, `DEFAULT_MAX_GENERATION_ATTEMPTS`, `DEFAULT_MAX_REWRITES`.
- Produces: `nodes.generate_node`, `nodes.verify_node`, `nodes.direct_node`; schemas `Verification(grounded, useful, reason)`.
- Produces: `graph.PREPARE`, `ROUTE`, `RETRIEVE`, `GRADE`, `REWRITE`, `WEB_SEARCH`, `GENERATE`, `VERIFY`, `DIRECT`, `after_route(state) -> str`, `after_grade(state) -> str`, `after_verify(state) -> str`, `build_graph() -> CompiledStateGraph`, `rag_app`.

- [ ] **Step 1: Write the failing generate/verify tests**

```python
def test_generate_node_includes_context_and_sources(monkeypatch):
    model = FakeModel(text="Atlas has three tiers [K1].")
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.generate_node({
        "question": "What are the Atlas tiers?",
        "relevant_documents": [handbook_chunk()],
        "web_documents": [],
        "generation_attempts": 0,
    })
    assert "[K1]" in result["generation"]
    assert result["sources"][0]["label"] == "K1"
    assert result["generation_attempts"] == 1

def test_generate_node_no_sources_returns_refusal(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: pytest.fail("must not call the model"))
    result = nodes.generate_node({"question": "q", "relevant_documents": [], "web_documents": []})
    assert "couldn't find" in result["generation"].lower()
    assert result["sources"] == []

def test_verify_node_returns_verdict(monkeypatch):
    model = FakeModel(structured=Verification(grounded=True, useful=True, reason="supported"))
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: model)
    result = nodes.verify_node({"question": "q", "generation": "a", "sources": [{"label": "K1"}]})
    assert result["grounded"] is True
    assert result["useful"] is True

def test_verify_node_falls_back_on_error(monkeypatch):
    monkeypatch.setattr(nodes, "get_language_model", lambda effort: BrokenModel())
    result = nodes.verify_node({"question": "q", "generation": "a", "sources": [{"label": "K1"}]})
    assert result["grounded"] is True
    assert "Verifier unavailable" in result["verification_reason"]
    assert result["useful"] is True
```

- [ ] **Step 2: Run the generate/verify tests to verify they fail**

Run: `uv run pytest tests/test_nodes_generate_verify.py -v`
Expected: FAIL with missing node functions.

- [ ] **Step 3: Implement the three nodes**

`generate_node` combines `relevant_documents + web_documents`, calls `build_context`, and returns the canned refusal without a model call when there are no sources. Otherwise it builds a system/user message pair with the context, question, and optional `retry_note`, calls the user-selected model, extracts text and usage metadata, and returns `generation`, `sources`, and an incremented `generation_attempts`. `verify_node` returns `grounded=False, useful=False` with a warning when there are no sources; otherwise calls the verifier and returns its verdict. On verifier failure, fail open with `grounded=True, useful=True` and `verification_reason="Verifier unavailable; answer was not checked."`. `direct_node` answers without retrieval and returns `sources=[]`, `grounded=True`, `useful=True`, and a direct-answer reason.

- [ ] **Step 4: Write the failing graph/decision tests**

```python
def test_after_grade_routes_to_generate_with_relevant_docs():
    assert after_grade({"route": "knowledge_base", "relevant_documents": [object()], "rewrite_count": 0}) == GENERATE

def test_after_grade_rewrites_when_empty_and_under_cap():
    assert after_grade({"route": "knowledge_base", "relevant_documents": [], "rewrite_count": 0, "max_rewrites": 2}) == REWRITE

def test_after_grade_uses_web_when_rewrites_exhausted():
    assert after_grade({"route": "knowledge_base", "relevant_documents": [], "rewrite_count": 2, "max_rewrites": 2, "web_search_enabled": True}) == WEB_SEARCH

def test_after_verify_retries_usefulness_then_ends():
    state = {"sources": [{}], "grounded": True, "useful": False, "generation_attempts": 1, "max_generation_attempts": 2, "web_search_used": False}
    assert after_verify(state) == GENERATE
    state["generation_attempts"] = 2
    assert after_verify(state) == END

def test_after_verify_never_loops_without_sources():
    assert after_verify({"sources": [], "grounded": False, "useful": False}) == END

def test_build_graph_compiles_with_expected_nodes():
    graph = build_graph()
    names = set(graph.get_graph().nodes)
    assert {"prepare", "route", "retrieve", "grade", "rewrite", "web_search", "generate", "verify", "direct"} <= names
```

- [ ] **Step 5: Run the graph tests to verify they fail**

Run: `uv run pytest tests/test_graph.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.graph`.

- [ ] **Step 6: Implement `agentic_rag/graph.py`**

Wire the graph exactly as the spec's diagram. `after_route` maps `knowledge_base`/`both` to `RETRIEVE`, `web_search` to `WEB_SEARCH`, `direct` to `DIRECT`, and anything unknown to `RETRIEVE`. `after_grade` checks `route == "both"` first, then relevant documents, then rewrite capacity, then web availability, then generate. `after_verify` checks for no sources first, then success, then usefulness retries, then groundedness web fallback, then end. Compile once into `rag_app`.

- [ ] **Step 7: Run the tests and stage**

Run: `uv run pytest tests/test_nodes_generate_verify.py tests/test_graph.py -v`
Expected: PASS.
Run: `git add agentic_rag/nodes.py agentic_rag/graph.py tests/test_nodes_generate_verify.py tests/test_graph.py`

---

## Task 8: Runtime, session, and trace UI helpers

**Files:**
- Create: `agentic_rag/runtime.py`
- Create: `agentic_rag/session.py`
- Create: `agentic_rag/ui.py`
- Test: `tests/test_session.py`
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: `services.*`, `trace.*`, `config.*`.
- Produces in `runtime`: `get_embeddings`, `get_language_model`, `get_store`, `get_index_state`, `get_reranker`, `index_is_stale`, and `build_index`, all decorated with `@st.cache_resource` where they return resources; `build_index` delegates and clears caches.
- Produces in `session`: key constants, `DEFAULT_STATE`, `init_state(state)`, `init_session_state()`, `reset_chat()`, `reset_session()`, `set_pending_question(question)`, `pop_pending_question() -> str | None`.
- Produces in `ui`: `format_elapsed(ms) -> str`, `source_rows(sources) -> list[dict]`, `retrieval_rows(hits) -> list[dict]`, `render_header_badges(index_state, effort, retrieval_mode, rerank, web_enabled, chat_turns)`, `render_sources(sources, expanded=False)`, `render_trace(summary, show_details=False)`, `render_trace_summary(summary)`.

- [ ] **Step 1: Write the failing session/ui tests**

```python
def test_init_state_sets_defaults():
    state = {}
    init_state(state)
    assert state[EFFORT] == "Low"
    assert state[RETRIEVAL_MODE] == "Hybrid"
    assert state[RERANK] is True
    assert state[MESSAGES] == []

def test_format_elapsed():
    assert format_elapsed(999) == "999 ms"
    assert format_elapsed(1500) == "1.5 s"
    assert format_elapsed(65000) == "1m 5s"

def test_retrieval_rows_include_rank_and_scores():
    rows = retrieval_rows([hit(chunk_id="a", similarity=0.9, dense_rank=1, fused_score=0.03)])
    assert rows[0]["Rank"] == 1
    assert rows[0]["Similarity"] == 0.9
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_session.py tests/test_ui.py -v`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `runtime.py`**

Thin `@st.cache_resource` wrappers delegating to services. `runtime.build_index` calls `services.build_index`, then `services.clear_caches()`, then clears `runtime.get_index_state` so the next rerun reloads it.

- [ ] **Step 4: Implement `session.py` and `ui.py`**

`session.DEFAULT_STATE` holds the spec defaults. `init_state` uses `setdefault` on any mutable mapping. `reset_session` clears the Streamlit state and re-initializes defaults. `ui.format_elapsed` returns `"999 ms"`, `"1.5 s"`, or `"1m 5s"`. `ui.source_rows` and `ui.retrieval_rows` build plain dict rows for `st.dataframe`. `render_trace` renders a summary line, four metrics, and one bordered container per step; step details render only when `show_details` is true. Use Material icons and `st.badge`; no HTML/CSS.

- [ ] **Step 5: Run the tests and stage**

Run: `uv run pytest tests/test_session.py tests/test_ui.py -v`
Expected: PASS.
Run: `git add agentic_rag/runtime.py agentic_rag/session.py agentic_rag/ui.py tests/test_session.py tests/test_ui.py`

---

## Task 9: Turn runner and stream aggregation

**Files:**
- Create: `agentic_rag/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `graph.rag_app`, `trace.*`, `config.DEFAULT_*`.
- Produces: `TurnSettings(effort, retrieval_mode, rerank, top_k, web_enabled, max_web_results, max_rewrites=2)`, `TurnResult(answer, sources, trace, error=None)`, `run_turn(question, history, settings, graph=rag_app) -> Iterator[dict]`.

- [ ] **Step 1: Write the failing runner tests**

```python
def test_run_turn_aggregates_trace_and_final_answer():
    graph = FakeGraph([
        ("custom", step_event("route", "route", "complete", "Knowledge base")),
        ("updates", {"route": {"route": "knowledge_base", "route_reason": "internal"}}),
        ("custom", step_event("generate-1", "generate", "complete", "Answer ready")),
        ("updates", {"generate": {"generation": "Answer [K1].", "sources": [{"label": "K1"}]}}),
        ("updates", {"verify": {"grounded": True, "useful": True}}),
    ])
    events = list(run_turn("q", [], TurnSettings(...), graph=graph))
    final = events[-1]
    assert final["type"] == "final"
    assert final["result"].answer == "Answer [K1]."
    assert final["result"].trace.route == "knowledge_base"
    assert final["result"].trace.grounded is True

def test_run_turn_reports_errors_without_raising():
    class BrokenGraph:
        def stream(self, *args, **kwargs):
            raise RuntimeError("provider down")
    events = list(run_turn("q", [], TurnSettings(...), graph=BrokenGraph()))
    assert events[-1]["type"] == "final"
    assert "provider down" in events[-1]["result"].error
```

- [ ] **Step 2: Run the runner tests to verify they fail**

Run: `uv run pytest tests/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: agentic_rag.runner`.

- [ ] **Step 3: Implement `agentic_rag/runner.py`**

Build the input state with `question`, `original_question`, `history`, counters, and settings. Stream with `stream_mode=["updates", "custom"]` and `config={"recursion_limit": 25}`. For custom events, merge into `steps` and yield `{"type": "trace", "event": event}`. For updates, capture the node dict and yield `{"type": "node", "node": node, "update": update}`. After the stream, build `RunSummary` with `trace.summarize` and yield `{"type": "final", "result": TurnResult(...)}`. Catch exceptions, log them, and yield a final result with `error=str(exc)` and an empty answer.

- [ ] **Step 4: Run the tests and stage**

Run: `uv run pytest tests/test_runner.py -v`
Expected: PASS.
Run: `git add agentic_rag/runner.py tests/test_runner.py`

---

## Task 10: Streamlit entrypoint, sidebar, workflow page

**Files:**
- Create: `streamlit_app.py`
- Create: `app_pages/workflow.py`
- Create: `app_pages/ask.py` (wrapper)
- Create: `app_pages/knowledge.py` (wrapper)
- Create: `agentic_rag/views/__init__.py`
- Create: `agentic_rag/views/workflow.py`
- Create: `agentic_rag/views/ask.py` (placeholder render)
- Create: `agentic_rag/views/knowledge.py` (placeholder render)
- Test: `tests/test_app_boot.py`

**Interfaces:**
- Consumes: `session`, `ui`, `runtime`, `prompts.EXAMPLE_QUESTIONS`, `graph.rag_app`, `models.*`, `config.*`.
- Produces: `streamlit_app.py` with `st.set_page_config`, `session.init_session_state()`, sidebar, header badges, and `st.navigation` for `Ask`, `Knowledge base`, `Workflow`.
- Produces: `views.workflow.render()`, `views.ask.render()`, `views.knowledge.render()`.

- [ ] **Step 1: Write the failing boot test**

```python
def test_app_boots_without_exception(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file("streamlit_app.py", default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Agentic RAG Workbench"
    assert app.get("navigation")
```

- [ ] **Step 2: Run the boot test to verify it fails**

Run: `uv run pytest tests/test_app_boot.py -v`
Expected: FAIL because `streamlit_app.py` does not exist.

- [ ] **Step 3: Implement the entrypoint and sidebar**

Load `.env` before importing Streamlit-dependent modules. Configure `layout="wide"` and page icon `:material/hub:`. Sidebar: model badge, effort segmented control (`EFFORT_LEVELS`, key `session.EFFORT`), retrieval mode segmented control, top-k slider, rerank toggle, web fallback toggle, max web results slider in an advanced expander, index status, and a reset dialog. Header: title, caption, and `ui.render_header_badges` with index/retrieval/web/chat-turn state. Then `st.navigation([...], position="top").run()`.

- [ ] **Step 4: Implement the workflow view and page wrappers**

`views/workflow.py` renders the agentic-vs-traditional explanation, a curated Mermaid graph (`st.mermaid_chart`), a node catalog table, the trace legend, the model card, limitations, and an expander with `rag_app.get_graph().draw_mermaid()`. `app_pages/workflow.py` imports and calls `render()`. Create placeholder `render()` functions in the ask and knowledge views that write a short caption, so the app boots before Tasks 11–12.

**Test seam:** import `get_index_state`, `build_index`, and `index_is_stale` at module level in each view (`from agentic_rag.runtime import ...`) so tests can monkeypatch the view module's names. If Streamlit 1.68's `AppTest.from_function` is unavailable, add `tests/pages/<page>_app.py` wrapper scripts that import and call `render()`, and use `AppTest.from_file` instead.

- [ ] **Step 5: Run the boot test and stage**

Run: `uv run pytest tests/test_app_boot.py -v`
Expected: PASS (or skip if `AppTest` cannot inspect navigation; then assert no exception and the title only).
Run: `git add streamlit_app.py app_pages agentic_rag/views tests/test_app_boot.py`

---

## Task 11: Knowledge base page — inventory, rebuild, retrieval playground

**Files:**
- Modify: `agentic_rag/views/knowledge.py`
- Test: `tests/test_knowledge_view.py`

**Interfaces:**
- Consumes: `runtime.get_index_state`, `runtime.build_index`, `runtime.index_is_stale`, `runtime.get_embeddings`, `retrieval.retrieve`, `RetrievalConfig`, `config.load_manifest`, `prompts.EXAMPLE_QUESTIONS`, `session.PENDING_QUESTION`.
- Produces: `views.knowledge.render()`.

- [ ] **Step 1: Write the failing knowledge-view tests**

```python
def test_knowledge_page_shows_inventory_and_build_button(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", lambda: None)
    app = AppTest.from_function(knowledge_view.render)
    app.run()
    assert not app.exception
    assert any("Build index" in button.label for button in app.button)
    assert app.get("dataframe")

def test_knowledge_page_shows_stale_warning(monkeypatch):
    monkeypatch.setattr(knowledge_view, "get_index_state", lambda: fake_index_state())
    monkeypatch.setattr(knowledge_view, "index_is_stale", lambda meta: True)
    app = AppTest.from_function(knowledge_view.render)
    app.run()
    assert any("stale" in warning.value.lower() for warning in app.warning)

def test_knowledge_page_retrieval_playground_runs(monkeypatch):
    # Seed an index, a fake embedding, and a fake retrieve result.
    ...
    assert app.get("dataframe")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_knowledge_view.py -v`
Expected: FAIL because the placeholder render has no inventory/build button.

- [ ] **Step 3: Implement the knowledge view**

Render four metrics (documents, chunks, embedding, built at), the document inventory table (manifest + per-doc chunk counts), a build/rebuild button with `st.status` progress, a stale warning, and the retrieval playground form. The playground embeds the query, calls `retrieve`, stores the result in session state, and renders the rank table plus expandable chunks. Add example pills for KB and Both that set the pending question and `st.switch_page("app_pages/ask.py")`.

- [ ] **Step 4: Run the tests and stage**

Run: `uv run pytest tests/test_knowledge_view.py -v`
Expected: PASS.
Run: `git add agentic_rag/views/knowledge.py tests/test_knowledge_view.py`

---

## Task 12: Ask page — chat, live trace, examples, follow-ups

**Files:**
- Modify: `agentic_rag/views/ask.py`
- Test: `tests/test_ask_view.py`

**Interfaces:**
- Consumes: `runtime.get_index_state`, `runtime.build_index`, `runner.run_turn`, `TurnSettings`, `session.*`, `ui.*`, `prompts.EXAMPLE_QUESTIONS`.
- Produces: `views.ask.render()`.

- [ ] **Step 1: Write the failing ask-view tests**

```python
def test_ask_page_empty_state_shows_index_warning(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", lambda: None)
    app = AppTest.from_function(ask_view.render)
    app.run()
    assert not app.exception
    assert any("index" in warning.value.lower() for warning in app.warning)
    assert not app.chat_input

def test_ask_page_empty_chat_shows_example_pills(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", lambda: fake_index_state())
    app = AppTest.from_function(ask_view.render)
    app.run()
    assert not app.exception
    assert app.get("pills")

def test_ask_page_seeded_history_renders_sources(monkeypatch):
    monkeypatch.setattr(ask_view, "get_index_state", lambda: fake_index_state())
    app = AppTest.from_function(ask_view.render)
    app.session_state["messages"] = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi", "sources": [{"label": "K1", "title": "Handbook"}], "trace": fake_trace()},
    ]
    app.run()
    assert not app.exception
    assert any("hi" in markdown.value for markdown in app.markdown)
    assert app.chat_input

def test_ask_page_processes_pending_question(monkeypatch):
    # Monkeypatch run_turn to yield a trace and a final TurnResult.
    # Set session PENDING_QUESTION; run; assert the assistant message is stored.
    ...
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_ask_view.py -v`
Expected: FAIL because the placeholder render has no chat.

- [ ] **Step 3: Implement the ask view**

Render a left chat column and a right trace column. Show the empty-state example pills grouped by `EXAMPLE_QUESTIONS`. Handle `PENDING_QUESTION` before `st.chat_input`. On submit: capture prior history, append the user message, run `runner.run_turn`, update the live trace, render the answer and sources, append the assistant message with `sources` and `trace`, and `st.rerun()`. On error, show `st.error` and keep the user turn. If the index is missing, show the build callout, a Build button, and return before any model call. If `get_api_key("OPENAI_API_KEY")` is missing, show setup guidance and keep history visible without rendering `st.chat_input`.

- [ ] **Step 4: Run the tests and stage**

Run: `uv run pytest tests/test_ask_view.py -v`
Expected: PASS.
Run: `git add agentic_rag/views/ask.py tests/test_ask_view.py`

---

## Task 13: AppTest smoke suite for all pages and failure paths

**Files:**
- Create: `tests/test_app_smoke.py`
- Modify: `tests/test_app_boot.py` (if needed)

**Interfaces:**
- Consumes: the three view `render()` functions, `session`, `runtime`, `runner`.

- [ ] **Step 1: Write the smoke tests**

Cover:
- Entrypoint boots; title and navigation render; no exception.
- Workflow page renders the Mermaid chart and node catalog.
- Missing OpenAI key: Ask and Knowledge show setup guidance, no traceback.
- Missing index: Ask shows the build callout and no chat input.
- Seeded index + seeded messages: Ask renders history, sources, trace expander.
- Knowledge page with a fake index renders the playground.
- A fake runner result renders an assistant message and stores it.

- [ ] **Step 2: Run the smoke suite to verify failures**

Run: `uv run pytest tests/test_app_smoke.py -v`
Expected: FAIL for any page that still crashes or omits the required element.

- [ ] **Step 3: Fix the views/entrypoint until the smoke suite passes**

Do not weaken assertions; fix the UI code or the test fixture. Keep monkeypatching at the view-module level.

- [ ] **Step 4: Run the full suite and stage**

Run: `uv run pytest -v`
Expected: PASS, no API calls.
Run: `git add tests/test_app_smoke.py tests/test_app_boot.py`

---

## Task 14: Remove legacy app, update README, rebuild index, live verification

**Files:**
- Delete: `src/` (entire directory)
- Delete: `main.py`
- Delete: `requirements.txt`
- Delete: `tests/test_chains.py`
- Delete: `scripts/visualize_graph.py`
- Delete: old `vector_store/.chroma_db` contents
- Modify: `.gitignore` (ignore `vector_store/`, `data/rerank_cache/`, `.streamlit/secrets.toml`)
- Rewrite: `scripts/ingest.py`
- Rewrite: `README.md`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `services.build_index`, `config.load_manifest`, `documents.compute_source_hash`.
- Produces: a CLI `scripts/ingest.py` that rebuilds the index and prints a summary; a README documenting setup, pages, workflow, KB, examples, and limitations.

- [ ] **Step 1: Write the failing ingest test**

```python
def test_ingest_reports_counts(monkeypatch, tmp_path):
    # Monkeypatch services embedding/store with fakes; call the script's build function.
    summary = build_and_report(progress=None)
    assert summary["documents"] == 8
    assert summary["chunks"] > 0
```

- [ ] **Step 2: Rewrite `scripts/ingest.py`**

Expose `build_and_report(progress=None) -> dict` and `main()`. Load the manifest, print document titles, call `services.build_index`, print chunk count and index path, and return the summary. Use the same code path as the app; no duplicate chunking logic.

- [ ] **Step 3: Remove legacy files and update `.gitignore`**

Run:
```bash
git rm -r --cached vector_store
rm -rf src main.py requirements.txt tests/test_chains.py scripts/visualize_graph.py
rm -rf vector_store/.chroma_db
```
Add `vector_store/`, `data/rerank_cache/`, and `.streamlit/secrets.toml` to `.gitignore`. Do not remove `reference_revamp_3/`, `prompt.md`, `assets/`, or `data/knowledge_base/`.

- [ ] **Step 4: Rewrite the README**

Document: what the app is, why agentic RAG, the three pages, the graph, the Orrery Labs synthetic KB, the example questions, model/effort settings, embeddings/retrieval/reranking, setup (`uv sync`, `.env`, `uv run python scripts/ingest.py`, `uv run streamlit run streamlit_app.py`), testing, project structure, limitations, and author. Use the existing assets header if useful.

- [ ] **Step 5: Run static checks and the full test suite**

Run: `uv run ruff check .`
Run: `uv run pytest -v`
Expected: both pass.

- [ ] **Step 6: Rebuild the real index**

Run: `uv run python scripts/ingest.py`
Expected: 8 documents, > 0 chunks, index written to `vector_store/.chroma_db`.

- [ ] **Step 7: Live smoke the agent**

Run a Python snippet that calls `services.build_index` (if needed) and `runner.run_turn` with:
1. A knowledge-base question (`"How many recharge days do Orrery Labs employees get, and when do they expire?"`).
2. A web question (`"What is the current status of NASA's Artemis III mission?"`).
3. A both-sources question (`"How does Atlas's connector model compare with Neo4j's?"`).
4. A follow-up question after a KB turn.
For each, assert the final result has an answer, at least one source where expected, and a trace with the expected nodes. Print the route, step count, grounded/useful, and source labels.

- [ ] **Step 8: Hand off live UI validation to the owner**

Do not start a browser, Playwright, or any live-app automation. The owner will
run `uv run streamlit run streamlit_app.py` and report any UI errors. Keep the
hermetic `AppTest` suite and the backend live smokes as the automated gates.

- [ ] **Step 9: Stage the cleanup**

Run: `git add -A`
Expected: staged deletion of `src/`, `main.py`, `requirements.txt`, old tests/scripts, and the old vector store; staged README, `.gitignore`, `scripts/ingest.py`, and the new test.
Do not commit; the owner commits.

---

## Self-Review Notes

- Spec coverage: Tasks 1–9 cover config/models, KB, store, retrieval, trace, graph, services/session/UI, and runner; Tasks 10–13 cover navigation, all three pages, and smoke tests; Task 14 covers cleanup, docs, ingestion, and live verification.
- Review Focus: missing/stale index (Tasks 11–13), missing OpenAI key (Tasks 1, 13), missing/failing Tavily (Task 6), grader/verifier failure (Tasks 6–7), reranker failure (Task 4).
- Type consistency: `Chunk` is the single retrieval unit for KB and web; `IndexState` lives in `retrieval.py`; `services` owns the cache; `runtime` wraps it for Streamlit; `nodes` uses `services`; views use `runtime`.
- No step says "handle edge cases" without a concrete input; failure paths have named tests.

---

## Post-plan addendum: Streamlit Community Cloud ephemeral mode

**Trigger:** the owner plans to deploy on Streamlit Community Cloud and wants
the vector store to reset on every app restart.

**Constraints:** keep the local Python 3.14.3 interpreter; install no new Python
version; preserve the existing local persistent workflow.

- [x] Add `config.get_index_mode()` reading `RAG_INDEX_MODE` from env/secrets;
      default `persistent`; unknown values fall back with a warning.
- [x] Add ephemeral services mode: `chromadb.EphemeralClient`, one auto-build per
      process under a lock, no `index_meta.json` writes, stale check bypassed.
- [x] Move the FlashRank cache to the system temp directory in ephemeral mode.
- [x] Add an entrypoint spinner for the first ephemeral build and a sidebar mode
      caption.
- [x] Add `tests/test_config.py` and `tests/test_services.py` coverage; 102 tests
      pass and ruff is clean.
- [x] Add `.streamlit/secrets.toml.example` and a README Cloud deployment section.
- [x] Validate with real embeddings: 67 chunks built in memory, persistent
      `index_meta.json` untouched, top hit = handbook “Time off”.
- [x] Keep `requires-python = ">=3.14"` and `.python-version = 3.14.3`; Cloud
      must select Python 3.14. No second interpreter is installed.

---

## Post-plan addendum: Trace inspection page

**Trigger:** the owner asked to remove the duplicate right-side trace and make
completed traces a full page between Ask and Knowledge base.

- [x] Add session trace records (`TRACES`, `SELECTED_TRACE`, `trace_id` on
      assistant messages) and clear them on reset.
- [x] Enrich trace evidence with full retrieved chunk text, full web result
      text, and the grade reason.
- [x] Make Ask full-width; remove the right panel, `LAST_RUN`,
      `show_trace_details`, and `render_live_trace`.
- [x] Add a compact trace summary and **View full trace** button under each
      answer; the button selects the run and switches pages.
- [x] Add the Traces page with overview table, selector, full question/answer/
      sources, and every step expanded.
- [x] Add Traces to the top navigation between Ask and Knowledge base.
- [x] Add AppTest coverage for empty/seeded/selected traces and the
      View full trace button; update the smoke navigation.
- [x] Update README/spec UI descriptions and project structure.

---

## Post-plan addendum: Chat sessions sidebar

**Trigger:** the owner asked for ChatGPT-style chat sessions in the sidebar,
with settings hidden in a popover and session-only histories.

- [x] Refactor session state to `CHATS` / `ACTIVE_CHAT`; each chat owns messages,
      traces, selected trace, title, and timestamps.
- [x] Add New chat, chat switching, per-chat delete, Reset all chats, and a
      Settings popover in the sidebar.
- [x] Keep settings out of the sidebar body; move them into the popover.
- [x] Make Ask and Traces operate on the active chat.
- [x] Add AppTest coverage for new/switch/delete/reset/settings and per-chat
      messages/traces.
- [x] Update README/spec structure and UI descriptions.
