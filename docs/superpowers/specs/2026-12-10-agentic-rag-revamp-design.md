# Agentic RAG Workbench — Revamp Design

**Date:** 2026-12-10
**Status:** Approved design, pending spec review
**Owner:** Muhammad Cikal Merdeka
**Reference:** `reference_revamp_3/` (Streamlit patterns, not visual copy)

## 1. Context

The existing project is a Gradio chat app over a Lilian Weng web-scraped Chroma
index. The environment has been recreated, but the installed dependency set no
longer includes Gradio or Streamlit, so the current UI cannot run. The backend
also carries real defects that make a like-for-like migration unwise:

- `src/nodes/generate.py` returns `documents` into a state key declared with
  `operator.add`, doubling the document list on every generation/retry.
- The graph has no query-rewrite loop and no retry/step cap. A
  `not_supported` verification can bounce between `generate` and `web_search`
  indefinitely.
- `src/nodes/websearch.py` instantiates an unused module-level Tavily tool,
  appends to a local list it then discards, and has no failure handling.
- `scripts/visualize_graph.py` imports `setup_logging` from `src.core`, which
  does not export it; the script is broken.
- `requirements.txt` duplicates and drifts from `pyproject.toml`; `pytest` is a
  runtime dependency.
- `src/frontend/app.py` yields the final state three times, truncates the status
  log to ten lines, and relies on Gradio-only CSS.
- `src/core/logging.py` is a second, unused logging setup.
- Tests are live API integration tests that require an index and an API key at
  import time; there are no hermetic tests.
- The router prompt and ingestion URLs still describe the old Lilian Weng
  knowledge base; the model is hardcoded to `gpt-4.1-mini`.

The revamp replaces the UI, refreshes the workflow, and removes the dead paths
rather than porting them forward.

## 2. Goals

1. Deliver a polished Streamlit application that follows the installed
   `developing-with-streamlit` skills: native theming, chat elements, native
   layout, no custom CSS for theming.
2. Make the agentic RAG process visible: planning, retrieval, grading, query
   rewriting, web fallback, generation, and verification must each appear as an
   inspectable step with a decision and evidence.
3. Replace the generic web-scraped knowledge base with a synthetic, internally
   consistent corpus that cannot be answered from the public internet.
4. Use **GPT-6 Luna only** (`gpt-6-luna`) with reasoning effort levels
   `None`, `Low`, `Medium`, `High`; no Claude model, no temperature.
5. Remove dead code, stale dependencies, and broken scripts; leave a clean,
   testable package.
6. Keep the app runnable locally with the credentials already in `.env`
   (`OPENAI_API_KEY`, `TAVILY_API_KEY`).

## 3. Non-goals

- No multi-user authentication, database-backed conversation persistence, or
  deployment-specific infrastructure.
- No document upload UI; the knowledge base is a curated, versioned corpus.
- No local embedding model in this revamp (avoids the torch dependency).
- No image/vision analysis.
- No changes to `reference_revamp_3/`.
- No custom CSS for colors, fonts, or backgrounds; theming is native
  `.streamlit/config.toml`.
- No streaming of answer tokens. The answer appears when the graph completes;
  the trace streams live instead. (Token streaming can be a later addition.)

## 4. Architecture

### 4.1 File layout

```
streamlit_app.py                 # page config, sidebar, shared header, navigation
app_pages/
  ask.py                         # full-width chat + trace links
  traces.py                      # completed-trace inspector
  knowledge.py                   # KB inventory, rebuild index, retrieval playground
  workflow.py                    # agentic-RAG explainer, graph, node catalog
agentic_rag/
  __init__.py
  config.py                      # paths, constants, manifest, secret lookup
  models.py                      # GPT-6 Luna, embeddings, effort levels
  prompts.py                     # all prompt text
  documents.py                   # markdown loading, section-aware chunking
  store.py                       # persistent Chroma collection + index metadata
  retrieval.py                   # BM25 + RRF + optional FlashRank rerank
  state.py                       # AgentState TypedDict
  nodes.py                       # graph node implementations
  graph.py                       # StateGraph wiring + compiled app
  trace.py                       # trace event helpers + stream adapter
  services.py                    # Streamlit-free cached services (models, store, index)
  runtime.py                     # @st.cache_resource accessors
  session.py                     # session keys, defaults, resets
  ui.py                          # shared presentation helpers
  views/
    ask.py                       # full-width chat + trace links
    traces.py                    # completed-trace inspector
    knowledge.py                 # inventory, rebuild, playground
    workflow.py                  # graph explainer
data/knowledge_base/             # 8 markdown documents + manifest.json
scripts/ingest.py                # CLI rebuild using the same pipeline
tests/                           # pytest unit + AppTest smoke tests
.streamlit/config.toml           # Orrery light/dark theme
```

Legacy `src/`, `main.py`, `requirements.txt`, and the old test file are removed.
`reference_revamp_3/` and `prompt.md` are left untouched.

### 4.2 Navigation

- `streamlit_app.py` calls `st.set_page_config(layout="wide")`, loads `.env`,
  initializes session state, renders the sidebar, then `st.navigation(...,
position="top")` with `Ask`, `Traces`, `Knowledge base`, and `Workflow`.
- The sidebar is the chat-session switcher: New chat, the list of previous
  chats with delete actions, a Settings popover, and Reset all chats.
- Settings contains the model card, reasoning effort, retrieval mode, top-k,
  rerank, web fallback, advanced web settings, and index/key status.
- Reset all chats is behind a confirmation dialog.
- Page titles are handled by the entrypoint; page modules do not repeat them.

### 4.3 UI structure

**Ask page**

- Header badges: GPT-6 Luna + effort, index status, retrieval mode, web on/off.
- Full-width chat; `st.chat_input` spans the content area.
- The sidebar lists chat sessions; New chat starts fresh, clicking a title
  switches, and the trash icon deletes. Settings live in a sidebar popover.
- The live `st.status` panel lists each step as it completes.
- Empty chat shows example-question pills grouped as Knowledge base, Web, Both,
  and Direct. Selecting one submits it.
- Assistant messages render the answer, a compact source list with `[K#]` /
  `[W#]` labels, a compact trace summary, and a **View full trace** button that
  selects the run and switches to the Traces page.
- If the index is missing or stale, the page shows a callout with a Build/Rebuild
  button and a link to the Knowledge base page; no chat call is made.
- If `OPENAI_API_KEY` is missing, the page shows setup instructions and keeps
  existing messages visible.

**Traces page**

- Session-wide overview table of completed runs: question, route, verification,
  steps, elapsed, and timestamp.
- Selector for one run; defaults to the trace selected from Ask, otherwise the
  latest.
- Full-page detail: original question, standalone query, answer, cited sources,
  and every step with expanded evidence (retrieval ranks and full chunk text,
  grade verdicts and reason, rewrites, web results with full snippets, token
  usage, verifier verdict).
- Empty state points back to Ask.

**Knowledge base page**

- Metrics: documents, chunks, embedding model, index age.
- Document inventory table with title, category, file, chunks, and sections.
- Rebuild index button with an `st.status` progress sequence; shows a stale
  warning when the source hash differs from the index metadata. The retrieval
  playground is disabled while stale.
- Retrieval playground: query, mode, top-k, rerank, search; rank comparison
  table with dense rank, keyword rank, RRF score, rerank score, source, section,
  and preview; expandable chunk cards.
- Example questions for the KB and "Both" categories with a button to send them
  to the Ask page.

**Workflow page**

- Plain-language explanation of agentic RAG versus a fixed retrieve-then-generate
  pipeline.
- Theme-aware `st.mermaid_chart` diagram of the graph.
- Node catalog: purpose, inputs, outputs, and decision points for each node.
- Trace legend and model card.
- Limitations and a link to the source files.
- An expander showing the actual Mermaid generated by the compiled graph, for
  verification that the diagram matches the code.

### 4.4 Theme

Native `.streamlit/config.toml`, light and dark variants:

- Light: ivory `#F7F6F2` background, `#EFEDE6` secondary, `#191C1B` text,
  deep teal `#0F766E` primary, `#D8D5CB` borders, amber accent.
- Dark: `#0D1211` background, `#161D1B` secondary, `#E8EDEA` text,
  `#2DD4BF` primary, `#263330` borders.
- Fonts: Space Grotesk headings, Inter body, JetBrains Mono code, loaded from
  Google Fonts in `config.toml`.
- 8px base/button radius; link underlines off; sidebar border on.
- No custom CSS, `st.html` styling, or HTML color injection.

## 5. Agentic RAG workflow

### 5.1 Graph

```
START → prepare → route
route ─┬─ knowledge_base → retrieve → grade
       ├─ both           → retrieve → grade → web_search
       ├─ web_search     → web_search
       └─ direct         → direct → END

grade ─┬─ enough relevant       → generate
       ├─ no relevant, rewrites → rewrite → retrieve
       └─ no relevant, exhausted → web_search (if enabled) or generate

generate → verify
verify ─┬─ grounded and useful       → END
        ├─ not useful, attempts left → generate
        ├─ not grounded, web unused   → web_search → generate
        └─ otherwise                  → END (with warning)
```

Hard caps:

- `max_rewrites = 2` (configurable 1–3).
- `max_generation_attempts = 2` pre-web generation attempts. The web fallback
  path gets one final generation after adding web evidence, so a turn can make
  at most three generation calls: initial, usefulness retry, post-web answer.
- `max_web_searches = 1` per turn.
- LangGraph `recursion_limit = 25` as a final guard.

### 5.2 State

`AgentState` (TypedDict, `total=False`):

- `question`, `original_question`, `history`
- `route`, `route_reason`
- `documents`, `relevant_documents`, `web_documents`
- `rewrite_count`, `max_rewrites`
- `generation_attempts`, `web_search_used`
- `generation`, `sources`, `retry_note`
- `grounded`, `useful`, `verification_reason`
- `top_k`, `retrieval_mode`, `rerank`, `web_search_enabled`,
  `max_web_results`

No list reducer is used; each node replaces the lists it owns. This eliminates
the current document-duplication bug.

### 5.3 Nodes

| Node         | Behavior                                                                                                                                                                         | Decision/output                          |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| `prepare`    | If history exists, rewrite the follow-up into a standalone question with a low-effort model; otherwise pass through.                                                             | `question`, trace                        |
| `route`      | Structured-output planner chooses `knowledge_base`, `web_search`, `both`, or `direct` with a reason. If web is disabled, `web_search`/`both` are downgraded to `knowledge_base`. | `route`, `route_reason`                  |
| `retrieve`   | Dense Chroma search + BM25, fused with RRF, optional FlashRank rerank.                                                                                                           | `documents`, rank metadata               |
| `grade`      | One batched structured-output call grades every retrieved chunk; keeps relevant chunks.                                                                                          | `relevant_documents`, per-chunk verdicts |
| `rewrite`    | Rewrites the question for better retrieval and increments the counter.                                                                                                           | `question`, `rewrite_count`              |
| `web_search` | Tavily search, normalized into documents with titles/URLs; graceful failure.                                                                                                     | `web_documents`, `web_search_used`       |
| `generate`   | GPT-6 Luna at the user-selected effort, context with `[K#]` / `[W#]` IDs, citation and refusal instructions.                                                                     | `generation`, `sources`                  |
| `verify`     | Structured-output verifier returns `grounded`, `useful`, and a reason.                                                                                                           | verification fields                      |
| `direct`     | Answers greetings/meta questions without retrieval.                                                                                                                              | `generation`                             |

### 5.4 Routing conditions

- After grade:
  - at least one relevant document and route is `knowledge_base` → `generate`
  - route is `both` → `web_search` (KB context is kept)
  - no relevant documents and rewrites remain → `rewrite`
  - no relevant documents and rewrites exhausted → `web_search` if enabled,
    otherwise `generate` with a "not found" instruction
- After verify:
  - `grounded and useful` → end
  - `not useful` and generation attempts remain → regenerate with
    `retry_note`
  - `not grounded`, web not used, web enabled → web search then regenerate
  - otherwise → end; UI shows an "Unverified" badge and the verifier reason.

### 5.5 Retrieval

- Chunking: section-aware markdown split, `chunk_size=900`,
  `chunk_overlap=150`, headings preserved in metadata.
- Dense: Chroma persistent collection with cosine space, OpenAI
  `text-embedding-3-small`.
- Lexical: BM25 over the same chunks, tokenized lowercase alphanumerics.
- Fusion: reciprocal rank fusion with `k=60`; candidate count
  `max(top_k * 4, 20)` capped at the corpus size.
- Rerank: FlashRank `ms-marco-TinyBERT-L-2-v2`, default on; failures fall back
  to the fused order and add a visible note.
- Each result carries: `chunk_id`, title, filename, category, section,
  chunk index, dense rank, keyword rank, RRF score, similarity, rerank score.

### 5.6 Generation and verification

- System prompt: careful research assistant, answer only from supplied context,
  cite `[K#]`/`[W#]`, state clearly when the context is insufficient, never
  invent facts.
- Context block per chunk with source header, section, and text.
- Verification is one structured-output call over the question, sources, and
  answer. It does not rewrite the answer.
- Direct answers bypass verification and are labeled "Direct · no retrieval".

## 6. Knowledge base specification

### 6.1 Fictional company

**Orrery Labs** — a synthetic applied-AI company. All facts are invented and
internally consistent; the corpus is labeled synthetic in the UI. Domains and
emails use `orrery.example`.

### 6.2 Documents

| ID           | File                            | Title                                  | Category        |
| ------------ | ------------------------------- | -------------------------------------- | --------------- |
| `handbook`   | `00_company_handbook.md`        | Orrery Labs employee handbook          | People & policy |
| `atlas`      | `01_atlas_platform.md`          | Atlas platform guide                   | Product         |
| `beacon`     | `02_beacon_operations.md`       | Beacon operations and incident runbook | Operations      |
| `cinder`     | `03_cinder_architecture.md`     | Cinder architecture and ownership      | Engineering     |
| `security`   | `04_security_and_privacy.md`    | Security and privacy policy            | Security        |
| `onboarding` | `05_onboarding_guide.md`        | Onboarding guide                       | People & policy |
| `atlas42`    | `06_atlas_4_2_release_notes.md` | Atlas 4.2 release notes                | Product         |
| `kestrel`    | `07_kestrel_postmortem.md`      | Kestrel outage postmortem              | Operations      |

Each document is 500–1,000 words with `#` title and `##` sections. A
`manifest.json` lists ID, file, title, category, and summary. The loader
validates unique IDs, existing files, and required fields.

### 6.3 Example questions

**Knowledge base**

1. How many recharge days do Orrery Labs employees get, and when do they expire?
2. What is the CFO approval threshold for a new vendor contract?
3. Which team owns Cinder, and who is on the primary on-call rotation?
4. What changed in Atlas 4.2, and which connector is deprecated?
5. What are the Sev-1 escalation steps for a Beacon outage?
6. What did the Kestrel postmortem identify as the root cause?
7. Can a new hire access production in their first week?
8. Summarize the Atlas pricing tiers and overage rates.

**Web search**

1. What are the latest EU AI Act obligations for general-purpose AI models?
2. What is the current status of NASA's Artemis III mission?
3. Compare Tavily and Exa search API pricing in 2026.
4. What are the new features in Python 3.15?
5. What is the weather in Jakarta today?
6. Who won the 2026 Nobel Prize in Physics?
7. What are the best places to visit in Indonesia in December?
8. Which models currently top the LMArena leaderboard?

**Both**

1. How does Atlas's connector model compare with Neo4j's?
2. How does Beacon's on-call policy compare with Google's SRE practices?
3. How does Cinder's architecture compare with Apache Airflow?
4. Is Orrery Labs' SOC 2 report current, and what do auditors expect for SOC 2
   in 2026?

**Direct**

1. What can you help me with?
2. How does this agent decide which sources to use?

## 7. Trace and streaming

- Nodes emit custom events through `langgraph.config.get_stream_writer`.
- Event shape:
  ```python
  {
      "type": "step",
      "id": "retrieve-1",
      "node": "retrieve",
      "title": "Retrieve from knowledge base",
      "status": "running" | "complete" | "warning" | "error",
      "summary": "Hybrid · 6 chunks · top similarity 0.82",
      "detail": "optional longer text",
      "data": {...},
      "iteration": 1,
      "elapsed_ms": 412,
  }
  ```
- The Ask page streams step labels into `st.status`, then reruns to persist the
  assistant message and a `trace_id`.
- Completed `RunSummary` records are stored in the active chat's `traces`; the
  Traces page renders the full trace with `show_details=True`. The Ask page
  shows only a compact summary and a **View full trace** link.
- Step data includes full retrieved/web text, per-chunk grades, rewritten
  queries, token usage, the source list, and verifier verdicts.
- The compact Ask summary shows steps, loops, elapsed time, web used, and
  verification status.

## 8. Models and configuration

- `MODEL_ID = "gpt-6-luna"`, `MODEL_LABEL = "GPT-6 Luna"`.
- `EFFORT_LEVELS = ("None", "Low", "Medium", "High")`, default `Low`.
- `ChatOpenAI(model=MODEL_ID, max_completion_tokens=8192,
reasoning_effort=effort.lower())`; no temperature.
- Business logic uses a Streamlit-free `services.py` cache for models,
  embeddings, the store, the index state, and the reranker. `runtime.py` wraps
  those accessors with `@st.cache_resource` for the UI and clears both caches
  after an index rebuild.
- Internal helper models:
  - routing, grading, condensation, verification: effort `None`
  - query rewrite: effort `Low`
  - final generation and direct answer: user-selected effort
- Embeddings: `OpenAIEmbeddings(model="text-embedding-3-small")`.
- Secrets: environment first, then Streamlit secrets; never logged.
- `MissingAPIKeyError` with actionable setup text.
- `.env` keeps `OPENAI_API_KEY` and `TAVILY_API_KEY`; existing LangSmith
  variables are left alone.

## 9. Dependencies

Add:

- `streamlit>=1.68.0`
- `rank-bm25>=0.2.2`
- `flashrank>=0.2.10`

Keep:

- `langchain-core`, `langchain-openai`, `langchain-chroma`, `langchain-tavily`,
  `langgraph`, `python-dotenv`, `numpy` (transitive), and `tiktoken` for token
  estimates and `langchain-openai` compatibility.

Remove:

- `gradio`
- `langchain-community` (no WebBaseLoader after the rewrite)
- `langchain` meta-package (no code imports it directly; the kept integrations
  depend on `langchain-core`)
- `pytest` from runtime dependencies; move to `[dependency-groups].dev`
- `requirements.txt`

`pyproject.toml` gets pytest and ruff configuration (`pythonpath = ["."]`,
`testpaths = ["tests"]`, line length 100, target py314).

## 10. Index lifecycle

- Chroma collection `orrery_kb_v1`, persisted at
  `vector_store/.chroma_db`; old collection/data removed. The legacy
  `vector_store/` files are removed from git tracking and the directory is
  ignored again, because the index is a derived artifact.
- Index metadata JSON at `vector_store/index_meta.json`:
  `built_at`, `document_count`, `chunk_count`, `embedding_model`,
  `chunk_size`, `chunk_overlap`, `source_hash`.
- Source hash is computed over the manifest and all document bytes. A mismatch
  shows a stale-index warning and disables retrieval until rebuild.
- `scripts/ingest.py` rebuilds using the same loader/chunker/store code as the
  app, prints a summary, and is safe to rerun.
- The Knowledge base page has a Build/Rebuild button. The Ask page links to it
  when the index is missing.
- The app does not silently build the index on import; index building is an
  explicit user action or CLI command.

## 11. Testing and acceptance

### Automated

- Document loader: manifest validation, section parsing, chunk metadata,
  source hash stability.
- Retrieval: tokenizer, BM25 ranking, RRF ordering, candidate caps, rerank
  fallback.
- Decisions: route downgrade when web is off, grade→rewrite/web/generate,
  verify→end/generate/web.
- Trace: event serialization, step merge, summary counts.
- Session: defaults, reset, last-run storage.
- AppTest smoke tests:
  - app boots without exception and renders the three pages;
  - Ask empty state shows examples and an index warning;
  - Knowledge base shows document inventory and build button;
  - Workflow renders the Mermaid diagram and node catalog;
  - seeded fake index renders retrieval playground;
  - missing API key shows setup guidance instead of crashing.
- `ruff check .` and `pytest` pass.

### Manual/live

- Rebuild the real index from the 8 documents.
- Run one KB question, one web question, one both-sources question, and one
  follow-up question; confirm routing, citations, trace, and verification.
- Confirm `streamlit run streamlit_app.py` serves without errors.
- Confirm the missing-index and missing-key paths render correctly.

## 12. Risks and tradeoffs

- **LLM latency:** many steps mean slower answers than single-pass RAG. Mitigated
  by low effort for internal steps, batched grading, and visible live trace.
- **Reranker download:** FlashRank downloads a small ONNX model on first use.
  Failure is handled by falling back to fused ranking with a note.
- **Fictional facts vs. web:** the router may occasionally send an Orrery Labs
  question to web search. The prompt and examples reduce this; the trace makes
  it visible.
- **No token streaming:** answers appear at completion. This is acceptable
  because the trace streams and the app is an inspection tool.
- **Session-only chat history:** refresh clears the conversation. Documented.
- **Python 3.14 + LangChain warning:** `pydantic.v1` compatibility emits a
  warning; it is benign for the APIs used. Do not suppress globally.

## 13. Implementation order

1. Scaffold `agentic_rag/` config, models, prompts, documents, store, retrieval.
2. Create the 8 KB documents and manifest; implement and test ingestion.
3. Implement state, nodes, graph, and trace; test decisions and graph compile.
4. Implement runtime/session/UI helpers and the three app pages.
5. Add theme, pyproject updates, and cleanup of legacy files.
6. Replace tests, run pytest/ruff, rebuild the index, and perform live smokes.

The detailed step-by-step implementation plan is produced by the
`writing-plans` skill after this spec is approved.

## 14. Streamlit Community Cloud deployment (post-approval addendum)

Streamlit Community Cloud provides an **ephemeral filesystem**. Files written by
the app disappear when the app reboots, and apps sleep after 12 hours without
traffic. A restart begins from a fresh copy of the repository. The app therefore
supports two explicit index modes:

- **Persistent** (default for local development): Chroma writes
  `vector_store/.chroma_db` and `vector_store/index_meta.json`; the index survives
  local restarts and is rebuilt by `scripts/ingest.py` or the Knowledge base page.
- **Ephemeral** (recommended for Cloud): Chroma uses
  `chromadb.EphemeralClient`; the index lives in process memory, is built
  automatically on the first request after a restart, and writes no vector-store
  files.

The mode is selected by `RAG_INDEX_MODE` (`persistent` | `ephemeral`), read from
the environment or Streamlit secrets. Unknown values fall back to `persistent`
with a warning. In ephemeral mode:

- `services.get_index_state()` auto-builds the 67-chunk index once per process
  under a lock. It returns `None` when `OPENAI_API_KEY` is missing so the UI can
  show setup guidance.
- `vector_store/index_meta.json` is not written; `services.index_is_stale()`
  returns `False` because the index is rebuilt from the current files on restart.
- The FlashRank reranker caches its ONNX model in the system temporary directory,
  not in the repository.
- The entrypoint shows a spinner while the first build runs; the Settings
  popover shows the active index mode.
- Chat sessions, completed traces, and settings remain in `st.session_state`
  and reset when the browser session or process ends.

Deployment requirements:

- `RAG_INDEX_MODE="ephemeral"` in Community Cloud secrets, alongside
  `OPENAI_API_KEY` and `TAVILY_API_KEY`.
- `uv.lock` is the dependency file Community Cloud recognizes; no separate
  `requirements.txt` is needed.
- `requires-python` is `>=3.14`; the local `.python-version` and target runtime
  are 3.14.3. Select Python 3.14 in Cloud; no second interpreter is installed by
  the app.
- `vector_store/` remains gitignored and is not deployed.

Acceptance for this addendum: unit tests prove ephemeral store selection,
single-build caching, and stale-check bypass; a real ephemeral smoke builds 67
chunks, leaves `index_meta.json` untouched, and retrieves the handbook “Time
off” chunk.

## 15. Trace inspection page (post-approval addendum)

The per-answer trace expanders and the right-side live trace panel duplicated
each other and hid evidence behind a toggle. The UI now separates live progress
from completed-run inspection:

- The Ask page is full-width. A transient `st.status` lists steps while the
  agent runs; each assistant answer keeps a compact trace summary and a **View
  full trace** button.
- A new **Traces** page sits between Ask and Knowledge base in the top
  navigation.
- Completed runs are stored in session state as records with
  `id`, `question`, `standalone_question`, `answer`, `sources`, `trace`
  (`RunSummary`), and `created_at`. Assistant messages store `trace_id`.
- The Traces page shows an overview table of every completed run, a selector
  (default: the run selected from Ask, otherwise the latest), and a full-page
  detail with question, standalone query, answer, sources, and every step
  expanded.
- Retrieval step data includes full chunk text; web step data includes full
  result text; grade step data includes the grader's reason. The Traces page
  always renders `show_details=True`.
- `Reset all chats` clears every chat, trace, and setting. Traces remain
  session-only.
- The old right-side trace panel, `LAST_RUN`, `show_trace_details`, and
  `render_live_trace` are removed.

Acceptance: AppTest proves the pending-question and example-pill flows, the
View full trace button selects the right trace, the Traces page empty/seeded/
selected/clear states, and the full trace renders retrieval evidence. The owner
confirms the live layout.

## 16. Chat sessions sidebar (post-approval addendum)

The app now behaves like a chat product with multiple conversations:

- `session.CHATS` is a dict of chat records; `session.ACTIVE_CHAT` is the active
  ID. Each record holds `id`, `title`, `created_at`, `updated_at`, `messages`,
  `traces`, and `selected_trace`.
- The sidebar has **New chat**, a newest-first chat list (active highlighted),
  a trash icon per chat, a **Settings** popover, and **Reset all chats**.
- New chat creates an empty session and switches to Ask. Selecting a title loads
  that chat. Deleting the active chat selects the newest remaining chat, or
  creates a fresh one if none remain.
- The title is derived from the first user message (truncated); empty chats are
  "New chat".
- Settings (effort, retrieval mode, top-k, rerank, web fallback, advanced web
  settings, index/key status) live in the sidebar popover. The main header
  badges still summarize the active configuration.
- The Ask page reads/writes the active chat; the Traces page shows the active
  chat's traces. Switching chats switches both.
- Everything is in `st.session_state`: a browser refresh or app restart starts
  with one fresh chat. Nothing is written to disk.
- `Reset all chats` clears every chat, trace, and setting and creates one fresh
  chat; the knowledge-base index is kept.

Acceptance: AppTest covers New chat, switching, deleting the active chat,
deleting the only chat, the settings popover, reset-all confirmation, per-chat
messages, and trace selection. The owner confirms the live sidebar layout.
