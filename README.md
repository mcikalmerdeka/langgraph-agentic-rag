# Agentic RAG Workbench

![Agentic RAG Workbench](assets/AI%20Agent%20with%20Langgraph.jpg)

An inspectable **agentic RAG** application built with **LangGraph** and
**Streamlit**. It plans which source to use, retrieves and grades evidence,
rewrites weak queries, falls back to web search, writes a cited answer, and
verifies that the answer is grounded and useful — with every step visible in a
live trace.

The knowledge base is a synthetic **Orrery Labs** corpus: eight internally
consistent documents about a fictional applied-AI company. It is intentionally
not general internet knowledge, so knowledge-base answers and web answers are
clearly distinguishable.

## Why agentic RAG?

Traditional RAG is a fixed single pass: retrieve context, then generate. If the
retrieval is weak, the model either guesses or refuses.

This app adds the agentic loop:

1. **Plan** the source: knowledge base, web, both, or direct.
2. **Retrieve** dense and keyword candidates, fused with reciprocal rank fusion.
3. **Grade** each chunk for relevance.
4. **Rewrite** the query and retry when the evidence is insufficient.
5. **Fall back** to Tavily web search when the local corpus cannot answer.
6. **Generate** a cited answer from the evidence.
7. **Verify** groundedness and usefulness, then retry or end.

The trace records the decision, evidence, and timing for every step, plus
token usage for the answer.

## Features

- **Four connected pages** — Ask, Traces, Knowledge base, and Workflow.
- **Chat sessions** — create, switch, and delete conversations from the sidebar;
  settings live in a compact popover.
- **Live progress + full trace inspector** — routing, retrieval, grading,
  rewriting, web fallback, generation, and verification, with complete evidence
  available on a dedicated Traces page.
- **Hybrid retrieval** — Chroma dense search plus BM25, fused with RRF
  (`k=60`), with optional FlashRank reranking.
- **Cited answers** — knowledge-base chunks use `[K#]` labels; web results use
  `[W#]` labels.
- **Follow-up aware** — follow-up questions are rewritten into standalone
  queries before retrieval.
- **Groundedness checks** — a verifier can retry generation or request web
  evidence, with hard retry caps.
- **GPT-6 Luna** — reasoning effort None / Low / Medium / High; no sampling
  temperature.
- **Native Streamlit theme** — Orrery light and dark themes, no custom CSS.
- **Hermetic tests** — unit tests plus Streamlit AppTest smoke coverage, with no
  network calls.

## Pages

### Ask

A full-width chat with the agent. The sidebar lists the current session’s
chats; **New chat** starts a fresh conversation, clicking a title switches to
it, and the trash icon deletes it. Each chat keeps its own messages and traces.
While a run is in progress, the status panel shows each step as it completes.
Each assistant answer keeps its sources and a compact trace summary; **View full
trace** opens that run on the Traces page. Empty chats show example questions
grouped by source.

### Traces

Inspect every completed answer from the current session. The overview table
shows the question, route, verification result, step count, and elapsed time.
Select a trace to see the full question, standalone query, answer, cited
sources, and every step with its evidence: retrieval ranks and full chunk text,
per-chunk grades, query rewrites, web results, token usage, and the verifier’s
reason. Traces are session-only.

### Knowledge base

Inspect the eight Orrery Labs documents, chunk and section counts, embedding
model, and index age. Rebuild the index with visible progress. The retrieval
playground exposes dense rank, keyword rank, RRF score, rerank score, source,
section, and preview for every retrieved chunk.

### Workflow

A plain-language explanation of agentic versus traditional RAG, the Mermaid
graph, a node catalog, the trace legend, the model card, and the actual compiled
graph from LangGraph.

### Chat sessions and settings

The sidebar is the session switcher: **New chat**, the list of previous chats,
delete icons, **Settings**, and **Reset all chats**. Settings contains the
reasoning effort, retrieval mode, top-k, rerank, web fallback, and advanced web
settings. Sessions are held in `st.session_state`, so a browser refresh or app
restart starts with one fresh chat; the Traces page always reflects the active
chat.

## Agent graph

```mermaid
flowchart TD
    START([Start]) --> PREPARE[Prepare question]
    PREPARE --> ROUTE{Plan sources}
    ROUTE -->|Knowledge base| RETRIEVE[Retrieve chunks]
    ROUTE -->|Both| RETRIEVE
    ROUTE -->|Web search| WEB[Search the web]
    ROUTE -->|Direct| DIRECT[Answer directly]
    RETRIEVE --> GRADE{Grade evidence}
    GRADE -->|Relevant| GENERATE[Write answer]
    GRADE -->|Not relevant| REWRITE[Rewrite query]
    GRADE -->|Rewrites exhausted| WEB
    GRADE -->|Both: add web| WEB
    REWRITE --> RETRIEVE
    WEB --> GENERATE
    GENERATE --> VERIFY{Grounded and useful?}
    VERIFY -->|Yes| END([End])
    VERIFY -->|No, retry| GENERATE
    VERIFY -->|Not grounded| WEB
    DIRECT --> END
```

Hard caps: up to two query rewrites, up to two generation attempts before web
fallback plus one final generation after web evidence, one web search per turn,
and a LangGraph recursion limit of 25.

## Knowledge base

The corpus is synthetic and lives in `data/knowledge_base/`:

| Document | Category |
| --- | --- |
| Orrery Labs employee handbook | People & policy |
| Atlas platform guide | Product |
| Beacon operations and incident runbook | Operations |
| Cinder architecture and ownership | Engineering |
| Security and privacy policy | Security |
| Onboarding guide | People & policy |
| Atlas 4.2 release notes | Product |
| Kestrel outage postmortem | Operations |

Example knowledge-base questions:

- How many recharge days do Orrery Labs employees get, and when do they expire?
- What is the CFO approval threshold for a new vendor contract?
- Which team owns Cinder, and who is on the primary on-call rotation?
- What changed in Atlas 4.2, and which connector is deprecated?
- What did the Kestrel postmortem identify as the root cause?

Example web questions:

- What are the latest EU AI Act obligations for general-purpose AI models?
- What is the current status of NASA's Artemis III mission?
- Compare Tavily and Exa search API pricing in 2026.

Example bridge questions (both sources):

- How does Atlas's connector model compare with Neo4j's?
- How does Beacon's on-call policy compare with Google's SRE practices?

## Models and retrieval

| Component | Choice |
| --- | --- |
| Language model | `gpt-6-luna` (GPT-6 Luna) |
| Reasoning effort | None / Low / Medium / High; default Low |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | Chroma, collection `orrery_kb_v1` |
| Lexical index | BM25 over the same chunks |
| Fusion | Reciprocal Rank Fusion, `k=60` |
| Reranker | FlashRank `ms-marco-TinyBERT-L-2-v2` (optional, default on) |
| Web search | Tavily |

The final answer uses the effort selected in Settings. Internal planning,
grading, condensation, and verification use a low-cost effort so the trace stays
responsive.

## Quick start

### 1. Install

```bash
uv sync
```

Python 3.14 is required. The local environment and `.python-version` use 3.14.3.
On Streamlit Community Cloud, select Python 3.14; the app does not install a
second interpreter.

### 2. Configure credentials

Create `.env` in the project root:

```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
# Optional: use an in-memory index (recommended for Streamlit Cloud)
# RAG_INDEX_MODE=ephemeral
```

`TAVILY_API_KEY` is optional; without it the agent can still answer from the
knowledge base, but web fallback is unavailable.

### 3. Build the index

```bash
uv run python scripts/ingest.py
```

This loads the eight documents, chunks them, embeds them with OpenAI, writes the
Chroma collection to `vector_store/.chroma_db`, and writes
`vector_store/index_meta.json`.

### 4. Run

```bash
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

You can also rebuild the index from the Knowledge base page.

## Deploying to Streamlit Community Cloud

Community Cloud gives each app an **ephemeral filesystem**: files written by the
app disappear when the app reboots, and apps sleep after 12 hours without
traffic. A sleeping app starts again from a fresh copy of the repository.

Use **ephemeral index mode** on Cloud:

1. Push the repository to GitHub.
2. Create the app at <https://share.streamlit.io> with `streamlit_app.py` as the
   entry point.
3. In **App settings → Secrets**, add:

```toml
OPENAI_API_KEY = "sk-..."
TAVILY_API_KEY = "tvly-..."
# Rebuild the Chroma index in memory on every process start.
RAG_INDEX_MODE = "ephemeral"
```

4. Deploy or reboot the app.

What ephemeral mode changes:

- Chroma uses an **in-memory** client (`chromadb.EphemeralClient`) instead of
  writing `vector_store/`.
- The index is built automatically on the first request after a restart, under a
  process lock. No manual `scripts/ingest.py` step is needed on Cloud.
- `vector_store/index_meta.json` is not written; there is no stale-index state
  to manage.
- The FlashRank reranker downloads its ~3.3 MB ONNX model into the system temp
  directory, not the repository.
- The first request after a wake-up takes a few seconds and makes a small OpenAI
  embedding call (67 chunks). Later requests use the cached index.

Chat sessions, completed traces, and settings are stored in `st.session_state`,
so they reset when a browser tab closes or the app restarts. The synthetic
knowledge-base documents are read-only files in the repository.

The repository intentionally does **not** include `vector_store/`; it is
gitignored. Cloud installs dependencies from `uv.lock` (recognized by Community
Cloud), so no separate `requirements.txt` is needed. If Cloud asks you to select
a Python version, choose **3.14**; the project requires 3.14 and does not install
a second interpreter.

Do **not** set `RAG_INDEX_MODE=persistent` on Cloud: it writes a local index that
disappears on the next restart and requires a manual build.

## Project structure

```text
streamlit_app.py                 # composition root: page config, sidebar, navigation
app_pages/
  ask.py                         # thin page entrypoint
  traces.py
  knowledge.py
  workflow.py
agentic_rag/
  config.py                      # paths, constants, manifest, secrets
  models.py                      # GPT-6 Luna, embeddings, effort levels
  prompts.py                     # prompt text, context builder, examples
  documents.py                   # markdown loading, section-aware chunking
  store.py                       # persistent Chroma collection and metadata
  retrieval.py                   # BM25, RRF, FlashRank reranking
  services.py                    # Streamlit-free cached services and indexing
  runtime.py                     # @st.cache_resource wrappers
  state.py                       # AgentState
  nodes.py                       # prepare, route, retrieve, grade, rewrite, web, generate, verify, direct
  graph.py                       # LangGraph wiring
  trace.py                       # trace events and run summary
  runner.py                      # turn streaming and aggregation
  session.py                     # chat sessions, settings, defaults, resets
  ui.py                          # badges, sources, trace renderer
  views/
    ask.py                       # full-width chat + trace links
    traces.py                    # completed-trace inspector
    knowledge.py                 # inventory, rebuild, playground
    workflow.py                  # graph explainer
data/knowledge_base/             # eight synthetic documents + manifest
scripts/ingest.py                # CLI index rebuild
tests/                           # unit + AppTest smoke tests
.streamlit/config.toml           # Orrery light/dark theme
```

## Testing and linting

```bash
uv run pytest
uv run ruff check .
```

The suite covers document loading and chunking, BM25/RRF/reranking, routing and
verification decisions, trace aggregation, session state, the turn runner, and
Streamlit AppTest smoke paths for all three pages and failure states. Tests use
fake models and stores; they do not call OpenAI or Tavily.

## Limitations

- The knowledge base is synthetic and read-only.
- Chat sessions and completed traces are session-only; a refresh clears them.
- On Streamlit Community Cloud, the index is in-memory and rebuilt after every
  process restart; the first request is slower.
- The index is local and derived; it is gitignored and rebuilt with the CLI or
  the Knowledge base page in persistent mode.
- Answers are not token-streamed; the trace streams instead.
- Verification can be wrong; the cited sources are the evidence.
- Web search depends on Tavily availability and quota.
- The app is a single-user workbench, not a multi-tenant service.

## Author

Developed by **Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
