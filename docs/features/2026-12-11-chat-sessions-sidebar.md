# Chat Sessions Sidebar — Implementation and Capabilities

**Status:** Implemented and tested
**Date:** 2026-12-11
**Scope:** ChatGPT-style multi-conversation workspace for the Streamlit app
**Related spec:** [`docs/superpowers/specs/2026-12-10-agentic-rag-revamp-design.md`](../superpowers/specs/2026-12-10-agentic-rag-revamp-design.md) §16

---

## 1. What the feature does

Before this change the app had exactly one conversation. `session.MESSAGES`,
`session.TRACES`, and `session.SELECTED_TRACE` were global keys, so every answer,
trace, and trace selection belonged to a single implicit chat.

The app now behaves like a chat product:

| Capability | Behavior |
| --- | --- |
| **New chat** | Creates an empty conversation, selects it, and navigates to Ask. |
| **Chat list** | Sidebar lists every conversation, newest activity first. |
| **Switch chat** | Clicking a title loads that chat's messages and traces. |
| **Active indicator** | The selected chat's title button uses the primary style. |
| **Delete chat** | Trash icon per row. Deleting the active chat selects the newest remaining chat; deleting the only chat creates a fresh empty one. |
| **Automatic titles** | The first user question becomes the chat title, whitespace-collapsed and truncated to 48 characters plus an ellipsis. |
| **Per-chat messages** | Each conversation owns its own transcript. |
| **Per-chat traces** | Each conversation owns its own completed `RunSummary` records. |
| **Per-chat trace selection** | `selected_trace` is stored inside the chat, so the Traces page remembers the last inspected run for that conversation. |
| **Settings popover** | All retrieval/model/web controls moved from the sidebar body into a collapsed `st.popover`. Settings remain global across chats. |
| **Reset all chats** | Confirmation dialog clears every chat, trace, and setting and creates one fresh chat. The knowledge-base index is kept. |
| **Session-only persistence** | Everything lives in `st.session_state`; no files, no database. A refresh or app restart starts fresh. |

The Ask page remains full-width and the Traces page remains a separate top-level
page. Only the state model and the sidebar changed.

---

## 2. Design decisions and rationale

### 2.1 Session-only, not disk-backed

Chats are held in `st.session_state`. This was an explicit product decision:

- It matches the requirement that deployed sessions start empty on every app
  start.
- It avoids a write path, file locking, cleanup jobs, and a gitignored data file.
- On Streamlit Community Cloud the filesystem is ephemeral anyway, so disk
  persistence would behave differently locally and in production.

**Trade-off:** a browser refresh loses all chats. The sidebar states this
explicitly: "Sessions are in-memory and reset on refresh."

### 2.2 One record per chat, with messages and traces inside

A chat is a plain `dict`, not a class. The codebase already uses dictionaries for
session records and trace records, and AppTest seeds them directly. Keeping
plain dictionaries preserves that testability and avoids a serialization layer
that would only matter if persistence were added later.

### 2.3 Settings stay global

Reasoning effort, retrieval mode, top-k, rerank, web fallback, and max web
results are app-level configuration, not conversation content. They live beside
the chat map in session state. Creating a new chat does **not** reset them;
changing them affects every chat.

**Trade-off:** two chats cannot use different retrieval settings. If per-chat
settings are ever needed, the settings keys can move into the chat record
without changing the sidebar shape.

### 2.4 Ordering follows activity, not selection

`list_chats()` sorts by `updated_at` descending. `updated_at` changes only when
messages or traces are added, not when a chat is merely selected. Browsing the
sidebar therefore does not reshuffle it under the user's cursor.

### 2.5 Titles are derived, not generated

Titles come from the first user message. This costs zero model calls, appears
immediately when the question is submitted, and cannot fail independently of
the run. A model-generated title would add latency and cost for a cosmetic gain.

### 2.6 Deleting the active chat falls back to the newest remaining chat

This is the least surprising behavior: the user lands on the most recently used
conversation. If no chats remain, the app creates a fresh empty chat so the UI
never has to render an "active chat missing" state.

---

## 3. Architecture at a glance

```text
streamlit_app.py                  composition root
├── session.init_session_state()  defaults + ensure one active chat
├── _render_chat_list()           sidebar: New chat, list, delete, Settings, reset
│   └── agentic_rag/session.py    all chat CRUD and active-chat resolution
├── header badges                 effort / index / retrieval / web / turn count
└── st.navigation(...)            Ask, Traces, Knowledge base, Workflow
    ├── agentic_rag/views/ask.py      reads/writes the active chat
    └── agentic_rag/views/traces.py   reads the active chat's traces
```

### File responsibilities

| File | Responsibility |
| --- | --- |
| `streamlit_app.py` | Boots session state, renders the sidebar and settings popover, owns the reset dialog, builds top navigation. |
| `agentic_rag/session.py` | State keys, defaults, chat record creation, active-chat resolution, CRUD, title derivation, reset helpers. |
| `agentic_rag/views/ask.py` | Renders the active chat history, runs turns, appends the user message, trace record, and assistant message. |
| `agentic_rag/views/traces.py` | Renders the active chat's trace overview and full trace detail. |
| `agentic_rag/ui.py` | Header badges, source rendering, compact and full trace rendering. |
| `tests/test_sidebar_sessions.py` | End-to-end AppTest coverage of the sidebar and per-chat isolation. |
| `tests/test_session.py` | Unit coverage of defaults, active-chat repair, and state isolation. |

---

## 4. Data model

### 4.1 Session-state keys

Defined in `agentic_rag/session.py`:

| Constant | Key string | Type | Purpose |
| --- | --- | --- | --- |
| `CHATS` | `"chats"` | `dict[str, dict]` | All conversations, keyed by chat ID. |
| `ACTIVE_CHAT` | `"active_chat"` | `str` | ID of the currently selected chat. |
| `EFFORT` | `"effort"` | `str` | Global reasoning effort. |
| `RETRIEVAL_MODE` | `"retrieval_mode"` | `str` | `"Hybrid"` or `"Dense"`. |
| `RERANK` | `"rerank_enabled"` | `bool` | FlashRank rerank toggle. |
| `TOP_K` | `"top_k"` | `int` | Retrieval depth. |
| `WEB_ENABLED` | `"web_enabled"` | `bool` | Web fallback toggle. |
| `MAX_WEB_RESULTS` | `"max_web_results"` | `int` | Web fallback result cap. |
| `PENDING_QUESTION` | `"pending_question"` | `str \| None` | Example-pill question waiting to be submitted. |
| `PLAYGROUND_RESULT` | `"playground_result"` | `Any` | Knowledge-page playground result; unrelated to chats. |

Defaults:

| Setting | Default |
| --- | --- |
| Effort | `"Low"` |
| Retrieval mode | `"Hybrid"` |
| Rerank | `True` |
| Top results | `6` |
| Web fallback | `True` |
| Max web results | `3` |

### 4.2 Chat record

```python
{
    "id": "8f14e45fceea167a5a36dedd4bea2543",  # uuid4().hex
    "title": "How many recharge days do employees get?",
    "created_at": "2026-12-11T17:00:00+00:00",   # ISO 8601, UTC
    "updated_at": "2026-12-11T17:00:05+00:00",   # ISO 8601, UTC
    "messages": [...],
    "traces": [...],
    "selected_trace": "b2f5c1...",               # or None
}
```

| Field | Meaning |
| --- | --- |
| `id` | Stable identity and Streamlit widget-key suffix. Generated with `uuid4().hex`. |
| `title` | `"New chat"` until the first user message, then derived. |
| `created_at` | Creation timestamp. Currently informational; not shown in the sidebar. |
| `updated_at` | Last content change. Drives sidebar ordering and delete fallback. |
| `messages` | Ordered transcript for this chat. |
| `traces` | Completed run records for this chat, in completion order. |
| `selected_trace` | ID of the trace last inspected on the Traces page for this chat. |

### 4.3 Message shape

User messages:

```python
{"role": "user", "content": "How many recharge days do employees get?"}
```

Assistant messages:

```python
{
    "role": "assistant",
    "content": "15 days, expiring on 31 December. [K1]",
    "sources": [...],
    "trace_id": "b2f5c1...",
}
```

Assistant messages deliberately store only a `trace_id`, not a second copy of
the `RunSummary`. The full trace lives once in `chat["traces"]`.

### 4.4 Trace record shape

Created by `agentic_rag/views/ask.py`:

```python
{
    "id": "b2f5c1...",                  # uuid4().hex
    "question": "...",                  # exact submitted question
    "standalone_question": "...",       # rewritten query, or None
    "answer": "...",
    "sources": [...],
    "trace": RunSummary(...),           # routing, steps, verification, timing
    "created_at": "2026-12-11T17:00:05+00:00",
}
```

### 4.5 Relationships

```mermaid
flowchart LR
    A[ACTIVE_CHAT id] --> B[chat record]
    B --> C[messages]
    B --> D[traces]
    B --> E[selected_trace]
    C -->|assistant.trace_id| D
    E -->|trace id| D
```

- `ACTIVE_CHAT` points at one key in `CHATS`.
- `messages` and `traces` are owned by that chat.
- An assistant message references its trace through `trace_id`.
- `selected_trace` references a trace in the same chat.

There are no cross-chat references, so deleting a chat deletes its messages and
traces atomically by dropping one dictionary entry.

---

## 5. State lifecycle

### 5.1 Boot

`streamlit_app.py` runs `session.init_session_state()` before rendering the
sidebar:

```python
session.init_session_state()
```

`init_state` does three things:

1. Applies every key in `DEFAULT_STATE` with `setdefault`, so existing widget
   values and settings are never overwritten on rerun.
2. Ensures `CHATS` exists and is non-empty. If empty, it creates one chat and
   selects it.
3. Repairs a missing or invalid `ACTIVE_CHAT` by selecting the chat with the
   highest `updated_at`.

```mermaid
flowchart TD
    A[init_state] --> B[apply defaults with setdefault]
    B --> C{CHATS empty?}
    C -->|yes| D[create one chat and select it]
    C -->|no| E{ACTIVE_CHAT valid?}
    E -->|yes| F[done]
    E -->|no| G[select newest chat by updated_at]
```

### 5.2 Defensive page initialization

Both page views also call:

```python
session.init_state(st.session_state)
```

This matters for AppTest page wrappers (`tests/pages/ask_app.py`,
`tests/pages/traces_app.py`), which run a page directly without executing
`streamlit_app.py`. It also makes each page safe if state is ever partially
cleared.

### 5.3 Active-chat resolution

Every accessor goes through `get_active_chat()`:

- `get_messages()` / `set_messages()`
- `get_traces()` / `add_trace()`
- `get_trace()`
- `get_selected_trace()` / `set_selected_trace()`
- `active_chat_id()`
- `touch_chat()`

`get_active_chat()` repeats the repair logic: if the active ID is missing it
falls back to the newest chat, and if there are no chats it creates one. This
means no caller has to handle an "active chat missing" case.

### 5.4 Timestamps and ordering

`_now()` returns `datetime.now(timezone.utc).isoformat()`. These strings are
lexicographically sortable because they are ISO 8601 with a fixed UTC offset.

`touch_chat()` updates `updated_at` and derives the title. It is called by:

- `set_messages()` — after the user message and after the assistant message.
- `add_trace()` — after a completed run.

It is **not** called by `select_chat()` or `set_selected_trace()`, so switching
chats or inspecting traces does not reorder the sidebar.

---

## 6. Sidebar implementation

`_render_chat_list()` in `streamlit_app.py` renders inside `with st.sidebar:`.

### 6.1 Layout

```text
GPT-6 Luna · Agentic RAG
[ + New chat                 ]   primary, full width
**Chats**
[ How many recharge days…  ] [🗑]  active row: primary title
[ What is the travel …     ] [🗑]  inactive row: secondary title
Sessions are in-memory and reset on refresh.
[ ⚙ Settings               ]   popover, full width
[ ↺ Reset all chats        ]   tertiary, full width
```

### 6.2 New chat

```python
if st.button("New chat", type="primary", icon=":material/add_comment:",
             width="stretch"):
    session.new_chat()
    _go_to_ask()
```

`session.new_chat()` creates a record with a fresh UUID, inserts it into
`CHATS`, and sets `ACTIVE_CHAT`. `_go_to_ask()` calls
`st.switch_page("app_pages/ask.py")`; outside a navigation context (AppTest
wrappers) it falls back to `st.rerun()`.

### 6.3 Chat list and switching

```python
active_id = session.active_chat_id()
for chat in session.list_chats():
    chat_id = chat["id"]
    columns = st.columns([4, 1], gap="small")
    if columns[0].button(
        session.chat_title(chat),
        key=f"chat_{chat_id}",
        type="primary" if chat_id == active_id else "secondary",
        width="stretch",
    ):
        session.select_chat(chat_id)
        st.rerun()
```

Details that matter:

- **Stable widget keys.** `chat_<id>` and `delete_<id>` are unique per chat, so
  Streamlit does not confuse one row's button with another's.
- **Active highlight.** The active title uses `type="primary"`; others use
  `type="secondary"`.
- **Rerun after mutation.** The sidebar is rendered before the page body. After
  changing `ACTIVE_CHAT`, `st.rerun()` is required so the current page reloads
  with the new chat's messages and traces.
- **Newest first.** `list_chats()` sorts by `updated_at` descending.
- **Fallback title.** `chat_title()` returns `"New chat"` for a missing or empty
  title.

Switching does not navigate. If the user is on Ask, the Ask page reloads with
the selected chat. If the user is on Traces, the Traces page reloads with the
selected chat's traces. This is covered by
`test_switching_chat_changes_the_traces_page`.

### 6.4 Delete

```python
if columns[1].button(
    "",
    key=f"delete_{chat_id}",
    icon=":material/delete:",
    help="Delete this chat",
):
    session.delete_chat(chat_id)
    st.rerun()
```

`delete_chat()` semantics:

| Case | Result |
| --- | --- |
| Delete an inactive chat | Chat is removed; active chat is unchanged. |
| Delete the active chat, others remain | Active becomes the remaining chat with the highest `updated_at`. |
| Delete the only chat | A new empty chat is created and selected. |
| Delete an unknown ID | `pop(..., None)` is a no-op; active selection is repaired on next access. |

There is no confirmation for a single chat deletion; the action is one click and
only affects in-memory state. The global "Reset all chats" action does have a
confirmation dialog because it clears everything.

### 6.5 Settings popover

All previous sidebar controls now live inside:

```python
with st.popover("Settings", icon=":material/settings:", width="stretch"):
    st.segmented_control("Reasoning effort", EFFORT_LEVELS,
                         key=session.EFFORT, required=True, ...)
    st.segmented_control("Retrieval mode", ["Hybrid", "Dense"],
                         key=session.RETRIEVAL_MODE, required=True, ...)
    st.slider("Top results", 1, 10, key=session.TOP_K)
    st.toggle("Rerank results", key=session.RERANK)
    st.toggle("Web fallback", key=session.WEB_ENABLED)
    with st.expander("Advanced", icon=":material/tune:"):
        st.slider("Max web results", 1, 5, key=session.MAX_WEB_RESULTS)
        st.caption("The agent rewrites up to two queries before web fallback.")
    # index mode and API-key status captions
```

Because each widget uses the session-state key directly (`key=session.EFFORT`,
etc.), no callback or manual copy is needed. The header badges read the same
keys and update on the next rerun.

The popover also contains:

- Index mode caption: `ephemeral (in-memory)` or `persistent (local)`.
- OpenAI key status: caption or warning.
- Tavily key status: caption or "web fallback unavailable" caption.

The main header still shows the active configuration as badges, so the most
important settings are visible without opening the popover.

### 6.6 Reset all chats

The sidebar button opens a dialog:

```python
@st.dialog("Reset all chats")
def confirm_reset() -> None:
    st.warning(
        "This clears every chat, trace, and setting for this browser session. "
        "The knowledge-base index is kept."
    )
    left, right = st.columns(2)
    if left.button("Reset everything", type="primary", width="stretch"):
        session.reset_session()
        st.rerun()
    if right.button("Cancel", width="stretch"):
        st.rerun()
```

`session.reset_session()` calls `st.session_state.clear()` and then
`init_session_state()`. Clearing removes chats, traces, selections, settings,
pending questions, and widget state. Re-initialization creates exactly one empty
chat with default settings.

The knowledge-base index is **not** touched because it lives in the runtime
layer (`vector_store/` locally, in-memory on Cloud), not in session state.

---

## 7. Chat title derivation

`touch_chat()` owns both the timestamp and the title:

```python
chat["updated_at"] = _now()
if chat.get("title", "New chat") != "New chat":
    return
for message in chat.get("messages", []):
    if message.get("role") != "user":
        continue
    content = " ".join(str(message.get("content", "")).split())
    if content:
        chat["title"] = content[:48] + ("…" if len(content) > 48 else "")
        return
```

Properties:

- **First user message only.** Later questions never rename the chat.
- **Whitespace collapsed.** Newlines and repeated spaces become single spaces.
- **48-character limit.** Longer titles get a single `…`; the full question is
  still stored in the message and trace.
- **Immediate.** The title is set when the user message is persisted, before the
  model runs. A failed run still leaves a titled chat.
- **No rename UI.** The title is display-only. A future rename feature would set
  `chat["title"]` directly and the guard would preserve it.

Examples:

| First question | Title |
| --- | --- |
| `How many recharge days do employees get?` | `How many recharge days do employees get?` (40 chars) |
| A 120-character question | First 48 characters + `…` |
| `  What   is\n the travel policy?  ` | `What is the travel policy?` |

---

## 8. Ask page integration

`agentic_rag/views/ask.py` is the only writer of chat content.

### 8.1 Rendering history

```python
def _render_history() -> None:
    for message in session.get_messages():
        ...
```

For each assistant message it renders:

1. The answer markdown.
2. Sources, if any.
3. A compact trace summary, if the linked trace or embedded trace exists.
4. A **View full trace** button when `trace_id` is present.

The button calls `_open_trace(trace_id)`:

```python
session.set_selected_trace(trace_id)
st.switch_page("app_pages/traces.py")
```

If page switching is unavailable (AppTest wrapper), it shows a success message
instead of navigating. The trace selection is still persisted in the active
chat.

Because history is read from the active chat, switching chats on Ask
immediately changes the visible transcript.

### 8.2 Running a turn

`_run_prompt()` follows a precise write order:

```mermaid
sequenceDiagram
    participant U as User
    participant A as Ask view
    participant S as session
    participant R as runner

    U->>A: submit question
    A->>S: prior = get_messages()
    A->>S: set_messages(prior + user)
    Note over S: touch_chat sets updated_at and title
    A->>R: run_turn(question, prior, settings)
    R-->>A: trace events + final result
    A->>S: add_trace(record with new trace id)
    A->>S: set_messages(current + assistant with trace_id)
    A->>A: st.rerun()
```

Key points:

- `prior` is snapshotted **before** the new user message is appended. The runner
  receives the conversation history up to, but not including, the current
  question, so the question is not duplicated in the prompt.
- The user message is persisted first. If the run fails, the question remains in
  the transcript and the sidebar title is set, but no assistant message or trace
  is added.
- The trace record is created before the assistant message so the message can
  reference a trace that already exists.
- The assistant message stores `trace_id`, not the trace object.
- `st.rerun()` re-renders the page from persisted state. During the run the
  answer is also rendered live; the rerun replaces that transient render with
  the stored history.

### 8.3 Example questions

On an empty chat, example pills call:

```python
session.set_pending_question(selected)
```

The next run pops it once:

```python
pending = session.pop_pending_question()
if pending:
    _run_prompt(pending)
    return
```

The early return prevents the chat input from also rendering in the same run.
`PENDING_QUESTION` is global and transient, not part of any chat record.

### 8.4 Header and trace count

- The header turn count is `(len(messages) + 1) // 2`: one per user/assistant
  pair, rounding up if a user message has no answer yet.
- The caption above the chat counts `session.get_traces()` for the active chat.
- Both update after switching because the whole entrypoint reruns.

### 8.5 Guards

The Ask page returns early, without hiding existing history, when:

- The index is missing: warning + **Build index** button.
- The index is stale: warning + **Rebuild index** button.
- `OPENAI_API_KEY` is missing: error + setup snippet, history still visible.

In all three cases the sidebar remains usable, so the user can switch chats or
open Settings.

---

## 9. Traces page integration

`agentic_rag/views/traces.py` reads only the active chat:

```python
traces = list(session.get_traces())
```

### 9.1 Empty state

If the active chat has no traces:

- Shows "No completed traces yet. Ask a question first."
- Offers a link to Ask (or a caption outside navigation context).

### 9.2 Overview table

For each trace it renders:

| Column | Source |
| --- | --- |
| `#` | Position in the active chat's trace list. |
| `Question` | First 80 characters of the recorded question. |
| `Route` | `RunSummary.route` with underscores replaced by spaces. |
| `Verification` | `Grounded`, `Unverified`, or `Not checked`. |
| `Steps` | Number of trace steps. |
| `Elapsed` | Formatted duration. |
| `Created` | Timestamp truncated to seconds. |

### 9.3 Selection semantics

```python
selected = session.get_selected_trace()
default_id = selected if selected in ids else ids[-1]
selected_id = st.selectbox("Inspect a trace", ids, index=ids.index(default_id), ...)
session.set_selected_trace(selected_id)
```

- The default is the chat's stored selection if it still exists.
- Otherwise it falls back to the most recently added trace (`ids[-1]`).
- The current selection is written back to the chat on every render, so it
  survives navigation within the chat.
- Selection is per chat: switching chats shows that chat's stored selection or
  its latest trace.

### 9.4 Detail panel

The selected trace renders:

- Question as a subheader.
- Route, elapsed time, and creation timestamp.
- Standalone query, if the agent rewrote the question.
- Answer.
- Sources, expanded.
- Full step-by-step trace with details (`ui.render_trace(..., show_details=True)`).

Switching chats while on Traces reruns the page and swaps the entire dataset and
detail panel. This is verified end-to-end by AppTest.

---

## 10. Trace linkage and lifecycle

A completed answer produces three linked artifacts:

```text
user message
assistant message ──trace_id──► chat.traces[] ──► RunSummary
                                      │
                                      └── id ◄── chat.selected_trace
```

Lifecycle:

1. `_run_prompt` streams the turn and receives a `TurnResult`.
2. It generates `trace_id = uuid4().hex`.
3. It appends a trace record to the active chat via `add_trace`.
4. It appends the assistant message with that `trace_id`.
5. On Ask, `_render_history` resolves `get_trace(trace_id)` inside the same chat.
6. On Traces, the selectbox writes the chosen ID to `selected_trace`.
7. Deleting the chat removes the messages, traces, and selection together.

If a message has a `trace_id` that no longer resolves, the Ask page silently
skips the trace summary and button. If `selected_trace` no longer resolves, the
Traces page falls back to the latest trace. No dangling reference can crash the
UI.

---

## 11. Persistence and isolation semantics

### 11.1 What survives what

| Event | Chats | Settings | Index |
| --- | --- | --- | --- |
| Streamlit rerun (widget interaction, page navigation) | Survive | Survive | Survive |
| Switching chats | Survive | Survive | Survive |
| Browser refresh / new tab | Reset to one empty chat | Reset to defaults | Survive locally; rebuilt on Cloud |
| App process restart | Reset | Reset | Persistent locally; rebuilt on Cloud |
| **Reset all chats** | Cleared, one fresh chat | Reset to defaults | Kept |
| Deleting one chat | Only that chat removed | Unchanged | Kept |

### 11.2 Why refresh clears chats

`st.session_state` is scoped to a browser session/WebSocket, not to the process.
A refresh establishes a new session, so `init_session_state()` runs against an
empty mapping and creates one fresh chat. This is exactly the requested
behavior and is stated in the sidebar and README.

### 11.3 Multiple tabs

Each browser tab has its own `st.session_state`, so two tabs have independent
chat lists and settings. This is a consequence of session-state scoping, not a
custom feature.

### 11.4 Memory characteristics

Chats are never evicted while the session lives. Each chat retains its full
transcript and every `RunSummary`. Memory therefore grows with usage until the
session ends. For the intended demo workload this is fine; a long-lived
production deployment would want a cap or retention policy.

---

## 12. Edge cases and failure behavior

| Situation | Behavior |
| --- | --- |
| `CHATS` is empty at boot | One empty chat is created and selected. |
| `ACTIVE_CHAT` is missing or points to a deleted ID | Newest chat by `updated_at` is selected; if none, one is created. |
| Delete the active chat | Newest remaining chat is selected. |
| Delete the only chat | A fresh empty chat is created and selected. |
| Delete an inactive chat | Active chat is unchanged. |
| First question is only whitespace | It is stripped in `_run_prompt`; nothing is submitted. |
| First question is very long | Title is truncated to 48 characters + `…`; full text remains in messages and traces. |
| Run fails after the user message is saved | User message and title remain; no assistant message or trace is added. The header turn count includes the unanswered turn. |
| Assistant message references a deleted trace | Trace summary and button are skipped; the answer still renders. |
| `selected_trace` is stale | Traces page falls back to the latest trace. |
| Switching chats on Traces | The page reruns and shows the newly active chat's traces. |
| Switching chats mid-run | Not possible in a single Streamlit script run; the sidebar is rendered before the page body. |
| Page switch outside `st.navigation` (AppTest) | Ask shows a success message; page links fall back to captions. |
| OpenAI key missing | History remains visible; chat input is replaced by setup guidance. |
| Index missing or stale | Build/rebuild prompt is shown; sidebar and Settings still work. |
| Reset all chats | Chats, traces, selections, settings, and widget state are cleared; index is kept. |
| New chat after changing settings | New chat uses the current global settings; settings are not reset. |

---

## 13. Testing

### 13.1 Strategy

- **Unit tests** for state initialization, active-chat repair, and per-state
  isolation (`tests/test_session.py`).
- **End-to-end AppTest** for the real entrypoint and real sidebar widgets
  (`tests/test_sidebar_sessions.py`).
- **View-level AppTest** for Ask and Traces behavior with seeded chats
  (`tests/test_ask_view.py`, `tests/test_traces_view.py`).
- **Smoke tests** for boot and page rendering (`tests/test_app_boot.py`,
  `tests/test_app_smoke.py`).

AppTest seeds chats directly:

```python
chat = fake_chat_record("c1", title="First chat", messages=[...])
app.session_state[session.CHATS] = {chat["id"]: chat}
app.session_state[session.ACTIVE_CHAT] = chat["id"]
```

`tests/fakes.py` provides `fake_chat_record` and `fake_trace_record` so tests do
not depend on the runner or the model.

### 13.2 Sidebar test coverage

| Test | What it proves |
| --- | --- |
| `test_new_chat_creates_an_empty_session` | New chat adds a second chat, selects it, and leaves it empty. |
| `test_switch_chat_loads_its_messages` | Clicking a title changes `ACTIVE_CHAT` and swaps the visible transcript. |
| `test_delete_active_chat_selects_another` | Deleting the active chat removes it and selects the newest remaining chat. |
| `test_delete_only_chat_creates_a_fresh_one` | Deleting the last chat leaves exactly one empty chat. |
| `test_switching_chat_changes_the_traces_page` | Switching chats on Traces swaps the trace dataset and detail panel. |
| `test_settings_are_in_a_popover` | Settings controls render inside the popover. |
| `test_settings_change_updates_the_header_badge` | Changing effort updates the header badge. |
| `test_reset_all_chats_creates_one_fresh_session` | Confirming reset leaves one chat and clears the rest. |

Supporting tests:

- `test_init_state_sets_defaults_and_one_chat`
- `test_init_state_does_not_overwrite_existing_values`
- `test_chats_are_not_shared_between_states`
- `test_init_state_selects_latest_chat_when_active_is_missing`
- Ask tests now assert against the active chat record instead of global keys,
  including title derivation and trace selection.
- Traces tests seed per-chat records and verify latest/selected behavior.

### 13.3 AppTest constraints

The page wrappers in `tests/pages/` run views without `streamlit_app.py`, so
`st.navigation` does not exist. Calls to `st.switch_page` and `st.page_link` are
wrapped in `try/except` and degrade to a message or caption. This keeps the
views testable without mocking Streamlit internals.

### 13.4 Verification commands

```bash
uv run pytest -q
uv run ruff check .
```

At the time of implementation: **123 tests passing**, `ruff` clean.

### 13.5 Manual checklist

1. Start the app: `uv run streamlit run streamlit_app.py`.
2. Ask a question; confirm the sidebar title changes from "New chat" to the
   question.
3. Click **New chat**; confirm Ask is empty and the previous chat remains listed.
4. Ask a different question; confirm the new title and two rows.
5. Switch between chats; confirm messages and traces swap.
6. Open Traces; confirm it shows only the active chat's traces.
7. Click **View full trace** under an older answer; confirm the correct trace
   opens.
8. Delete an inactive chat; confirm the active chat stays selected.
9. Delete the active chat; confirm the newest remaining chat is selected.
10. Delete the last chat; confirm one fresh empty chat appears.
11. Open **Settings**; change effort, retrieval mode, top-k, rerank, and web
    toggles; confirm the header badges update.
12. Use **Reset all chats** → **Reset everything**; confirm one empty chat and
    default settings remain, and the index still works.
13. Refresh the browser; confirm the session starts with one empty chat.

---

## 14. Limitations and future extensions

**Current limitations**

- No persistence across refresh or restart (by design).
- No chat rename, pin, search, or export.
- Settings are global, not per chat.
- No cap on the number of chats or traces retained in memory.
- Titles are derived from the first question only; no LLM-generated summary.
- No multi-user isolation beyond Streamlit's own session scoping.

**Natural extensions**

- **Disk persistence:** serialize `CHATS` to JSON/SQLite on change and load at
  boot. The chat record shape is already JSON-friendly except for the
  `RunSummary` object, which would need a dict serializer.
- **Per-chat settings:** move the settings keys into each chat record and have
  the sidebar read/write the active chat.
- **Rename/pin:** set `chat["title"]` directly; `touch_chat` already preserves
  non-default titles. Add a `pinned` field and adjust `list_chats()` sorting.
- **Retention:** cap chats or traces per chat, evicting the oldest by
  `updated_at`.
- **Export:** write a chat's messages and trace records to Markdown/JSON.
- **Auth-scoped history:** replace session state with a user-scoped store if the
  app ever needs cross-device history.

---

## 15. Change inventory

| Area | Change |
| --- | --- |
| `agentic_rag/session.py` | Replaced global `MESSAGES`/`TRACES`/`SELECTED_TRACE` with `CHATS` + `ACTIVE_CHAT`; added chat CRUD, title derivation, per-chat accessors, reset. |
| `streamlit_app.py` | Added sidebar chat list, New chat, delete, Settings popover, reset dialog; header turn count now reads the active chat. |
| `agentic_rag/views/ask.py` | Reads/writes the active chat; stores `trace_id` links; guards page switching. |
| `agentic_rag/views/traces.py` | Reads the active chat's traces and selection; falls back to the latest trace. |
| `tests/fakes.py` | Added `fake_chat_record`. |
| `tests/test_session.py` | Rewritten for chat-state defaults and repair. |
| `tests/test_sidebar_sessions.py` | New end-to-end sidebar suite. |
| `tests/test_ask_view.py`, `tests/test_traces_view.py`, `tests/test_app_smoke.py` | Seeded per-chat records instead of global keys. |
| `README.md` | Documented chat sessions, sidebar behavior, and session-only persistence. |
| Design spec and plan | Added the chat-session addendum and checklist. |

No new dependencies were introduced. The app still runs on Python 3.14 and
Streamlit 1.68.
