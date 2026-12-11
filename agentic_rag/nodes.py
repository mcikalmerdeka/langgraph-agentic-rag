"""LangGraph nodes for the agentic RAG workflow."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

from . import trace
from .config import (
    DEFAULT_MAX_REWRITES,
    DEFAULT_MAX_WEB_RESULTS,
    DEFAULT_RERANK,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    MAX_HISTORY_MESSAGES,
    get_api_key,
)
from .documents import Chunk
from .models import (
    CONDENSE_EFFORT,
    DEFAULT_EFFORT,
    GRADER_EFFORT,
    REWRITE_EFFORT,
    ROUTER_EFFORT,
    VERIFY_EFFORT,
)
from .prompts import (
    CONDENSE_SYSTEM,
    DIRECT_SYSTEM,
    DOCUMENT_ONLY_INSTRUCTIONS,
    GENERATE_SYSTEM,
    GRADE_SYSTEM,
    REWRITE_SYSTEM,
    ROUTER_SYSTEM,
    VERIFY_SYSTEM,
    build_context,
)
from .retrieval import RetrievalConfig, retrieve
from .services import (
    get_embeddings,
    get_index_state,
    get_language_model,
    get_reranker,
    get_store,
)


class CondensedQuestion(BaseModel):
    """A follow-up rewritten as a standalone retrieval question."""

    question: str = Field(description="The standalone question, with no preamble.")


class RouteDecision(BaseModel):
    """The planner's source decision."""

    route: Literal["knowledge_base", "web_search", "both", "direct"] = Field(
        description="Where the assistant should look before answering."
    )
    reason: str = Field(description="A short reason for the route.")


class GradeBatch(BaseModel):
    """Relevance verdicts for a batch of retrieved chunks."""

    relevant_indices: list[int] = Field(
        description="1-based indices of chunks that help answer the question."
    )
    reason: str = Field(description="A short reason for the verdicts.")


class RewrittenQuestion(BaseModel):
    """A retrieval query rewritten for better recall."""

    question: str = Field(description="The rewritten question, with no preamble.")


class Verification(BaseModel):
    """The verifier's groundedness and usefulness verdict."""

    grounded: bool = Field(description="Every factual claim is supported by the sources.")
    useful: bool = Field(description="The answer resolves the question.")
    reason: str = Field(description="A short reason for the verdicts.")


def _response_text(response: Any) -> str:
    """Extract text from a chat model response."""
    text = getattr(response, "text", None)
    if text:
        return str(text)

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _invoke_structured(model: Any, schema: type[BaseModel], messages: list[Any]) -> Any:
    """Invoke structured output through one seam that tests can patch."""
    return model.with_structured_output(schema).invoke(messages)


def _history_messages(history: list[dict[str, str]]) -> list[Any]:
    messages: list[Any] = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        role = message.get("role")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def prepare_node(state: dict[str, Any]) -> dict[str, Any]:
    """Resolve a follow-up into a standalone question."""
    question = str(state.get("question", "")).strip()
    original = str(state.get("original_question") or question)
    history = state.get("history") or []
    started = time.perf_counter()
    step_id = "prepare"

    trace.emit(trace.step_event(step_id, "prepare", "running", "Understanding the question"))
    if not question:
        trace.emit(
            trace.step_event(
                step_id,
                "prepare",
                "warning",
                "Empty question",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"question": "", "original_question": original}

    if not history:
        trace.emit(
            trace.step_event(
                step_id,
                "prepare",
                "complete",
                "No follow-up to resolve",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"question": question, "original_question": original}

    messages = [
        SystemMessage(content=CONDENSE_SYSTEM),
        *_history_messages(history),
        HumanMessage(
            content=(
                f"Follow-up question: {question}\n\n"
                "Standalone question:"
            )
        ),
    ]
    status = "complete"
    try:
        model = get_language_model(CONDENSE_EFFORT)
        result: CondensedQuestion = _invoke_structured(
            model, CondensedQuestion, messages
        )
        standalone = result.question.strip() or question
        summary = "Rewrote the follow-up for retrieval"
        detail = f"Standalone question: {standalone}"
    except Exception:  # noqa: BLE001 - fall back to the original question
        standalone = question
        status = "warning"
        summary = "Could not rewrite the follow-up"
        detail = "Using the original question."

    trace.emit(
        trace.step_event(
            step_id,
            "prepare",
            status,
            summary,
            detail=detail,
            data={"standalone_question": standalone},
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )
    )
    return {"question": standalone, "original_question": original}


def route_node(state: dict[str, Any]) -> dict[str, Any]:
    """Plan which source the assistant should use."""
    question = str(state.get("question", "")).strip()
    web_enabled = bool(state.get("web_search_enabled", True))
    started = time.perf_counter()
    step_id = "route"

    trace.emit(trace.step_event(step_id, "route", "running", "Planning the search"))
    messages = [
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(
            content=(
                f"Web search enabled: {web_enabled}\n\n"
                f"Question: {question}"
            )
        ),
    ]

    status = "complete"
    try:
        model = get_language_model(ROUTER_EFFORT)
        decision: RouteDecision = _invoke_structured(model, RouteDecision, messages)
        route = decision.route
        reason = decision.reason
    except Exception:  # noqa: BLE001 - default to the local corpus
        route = "knowledge_base"
        reason = "Router unavailable; defaulting to the knowledge base."
        status = "warning"

    if not web_enabled and route in {"web_search", "both"}:
        route = "knowledge_base"
        reason = f"{reason} Web fallback is disabled."

    trace.emit(
        trace.step_event(
            step_id,
            "route",
            status,
            f"Route: {route.replace('_', ' ')}",
            detail=reason,
            data={"route": route, "reason": reason},
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )
    )
    return {"route": route, "route_reason": reason}

def retrieve_node(state: dict[str, Any]) -> dict[str, Any]:
    """Retrieve candidate chunks from the knowledge base."""
    question = str(state.get("question", "")).strip()
    rewrite_count = int(state.get("rewrite_count", 0))
    step_id = f"retrieve-{rewrite_count}"
    mode = str(state.get("retrieval_mode", DEFAULT_RETRIEVAL_MODE))
    top_k = int(state.get("top_k", DEFAULT_TOP_K))
    rerank = bool(state.get("rerank", DEFAULT_RERANK))
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "retrieve", "running", "Searching the knowledge base"))
    index = get_index_state()
    if index is None:
        trace.emit(
            trace.step_event(
                step_id,
                "retrieve",
                "warning",
                "Knowledge base index is not built",
                detail="Build the index from the Knowledge base page.",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"documents": []}

    try:
        config = RetrievalConfig(
            mode=mode,
            rerank=rerank,
            top_k=top_k,
            max_rewrites=int(state.get("max_rewrites", DEFAULT_MAX_REWRITES)),
            max_web_results=int(state.get("max_web_results", DEFAULT_MAX_WEB_RESULTS)),
        )
        reranker = None
        if rerank:
            try:
                reranker = get_reranker()
            except Exception:  # noqa: BLE001 - retrieval falls back to fused order
                reranker = None

        query_embedding = get_embeddings().embed_query(question)
        result = retrieve(question, query_embedding, get_store(), index, config, reranker)
        hits = [
            {
                "chunk_id": hit.chunk.id,
                "title": hit.chunk.metadata.get("title"),
                "section": hit.chunk.metadata.get("section"),
                "filename": hit.chunk.metadata.get("filename"),
                "similarity": round(hit.similarity, 3),
                "dense_rank": hit.dense_rank,
                "lexical_rank": hit.lexical_rank,
                "fused_score": round(hit.fused_score, 4),
                "rerank_score": hit.rerank_score,
                "preview": hit.chunk.text[:180],
                "text": hit.chunk.text,
            }
            for hit in result.hits
        ]
        trace.emit(
            trace.step_event(
                step_id,
                "retrieve",
                "complete",
                f"{len(result.hits)} chunks · {mode}",
                detail=" ".join(result.notes),
                data={"query": question, "mode": mode, "hits": hits, "notes": result.notes},
                iteration=rewrite_count,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"documents": [hit.chunk for hit in result.hits]}
    except Exception as exc:  # noqa: BLE001 - surface the failure in the trace
        trace.emit(
            trace.step_event(
                step_id,
                "retrieve",
                "error",
                "Retrieval failed",
                detail=str(exc),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"documents": []}


def grade_node(state: dict[str, Any]) -> dict[str, Any]:
    """Grade retrieved chunks and keep the relevant ones."""
    question = str(state.get("question", "")).strip()
    documents = list(state.get("documents") or [])
    rewrite_count = int(state.get("rewrite_count", 0))
    step_id = f"grade-{rewrite_count}"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "grade", "running", "Grading retrieved chunks"))
    if not documents:
        trace.emit(
            trace.step_event(
                step_id,
                "grade",
                "warning",
                "No retrieved chunks to grade",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "relevant_documents": [],
            "verification_reason": "No retrieved chunks to grade.",
        }

    lines = [f"Question: {question}", "", "Chunks:"]
    for index, chunk in enumerate(documents, start=1):
        lines.append(
            f"[{index}] {chunk.metadata.get('title', 'Untitled')} | "
            f"{chunk.metadata.get('section', '')}"
        )
        lines.append(chunk.text[:1200])
        lines.append("")

    messages = [
        SystemMessage(content=GRADE_SYSTEM),
        HumanMessage(content="\n".join(lines)),
    ]

    try:
        model = get_language_model(GRADER_EFFORT)
        verdict: GradeBatch = _invoke_structured(model, GradeBatch, messages)
        relevant_indices = {
            index
            for index in verdict.relevant_indices
            if 1 <= index <= len(documents)
        }
        relevant = [documents[index - 1] for index in sorted(relevant_indices)]
        verdicts = [
            {
                "index": index,
                "title": chunk.metadata.get("title"),
                "section": chunk.metadata.get("section"),
                "relevant": index in relevant_indices,
                "preview": chunk.text[:160],
            }
            for index, chunk in enumerate(documents, start=1)
        ]
        trace.emit(
            trace.step_event(
                step_id,
                "grade",
                "complete",
                f"{len(relevant)}/{len(documents)} chunks relevant",
                detail=verdict.reason,
                data={"verdicts": verdicts, "relevant_count": len(relevant), "reason": verdict.reason},
                iteration=rewrite_count,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"relevant_documents": relevant}
    except Exception as exc:  # noqa: BLE001 - keep evidence rather than block
        verdicts = [
            {
                "index": index,
                "title": chunk.metadata.get("title"),
                "section": chunk.metadata.get("section"),
                "relevant": True,
                "preview": chunk.text[:160],
            }
            for index, chunk in enumerate(documents, start=1)
        ]
        trace.emit(
            trace.step_event(
                step_id,
                "grade",
                "warning",
                "Grader unavailable; kept all chunks",
                detail=str(exc),
                data={"verdicts": verdicts, "relevant_count": len(documents), "reason": str(exc)},
                iteration=rewrite_count,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "relevant_documents": documents,
            "verification_reason": "Grader unavailable; kept all retrieved chunks.",
        }


def rewrite_node(state: dict[str, Any]) -> dict[str, Any]:
    """Rewrite the question for a better retrieval attempt."""
    question = str(state.get("question", "")).strip()
    rewrite_count = int(state.get("rewrite_count", 0))
    step_id = f"rewrite-{rewrite_count + 1}"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "rewrite", "running", "Rewriting the query"))
    messages = [
        SystemMessage(content=REWRITE_SYSTEM),
        HumanMessage(content=f"Question: {question}\n\nRewritten question:"),
    ]

    status = "complete"
    try:
        model = get_language_model(REWRITE_EFFORT)
        result: RewrittenQuestion = _invoke_structured(
            model, RewrittenQuestion, messages
        )
        rewritten = result.question.strip() or question
        summary = "Rewrote the query"
        detail = f"New query: {rewritten}"
    except Exception as exc:  # noqa: BLE001 - retry with the original question
        rewritten = question
        status = "warning"
        summary = "Could not rewrite the query"
        detail = str(exc)

    trace.emit(
        trace.step_event(
            step_id,
            "rewrite",
            status,
            summary,
            detail=detail,
            data={"from": question, "to": rewritten, "attempt": rewrite_count + 1},
            iteration=rewrite_count + 1,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )
    )
    return {"question": rewritten, "rewrite_count": rewrite_count + 1}


def _normalize_web_results(results: list[Any]) -> list[Chunk]:
    """Convert Tavily results into retrievable chunks."""
    chunks: list[Chunk] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        url = str(result.get("url") or "")
        title = str(result.get("title") or "Web result")
        content = str(
            result.get("content") or result.get("snippet") or title
        ).strip()
        if not content:
            continue
        key = url or f"{title}:{content[:80]}"
        chunk_id = "web:" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        chunks.append(
            Chunk(
                id=chunk_id,
                text=content,
                metadata={
                    "chunk_id": chunk_id,
                    "source": "web",
                    "title": title,
                    "url": url,
                    "snippet": content[:240],
                    "score": result.get("score"),
                    "chunk_index": len(chunks),
                },
            )
        )

    for chunk in chunks:
        chunk.metadata["total_chunks"] = len(chunks)
    return chunks


def web_search_node(state: dict[str, Any]) -> dict[str, Any]:
    """Search the web through Tavily and normalize the results."""
    question = str(state.get("question", "")).strip()
    max_results = int(state.get("max_web_results", DEFAULT_MAX_WEB_RESULTS))
    step_id = "web-search"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "web_search", "running", "Searching the web"))
    api_key = get_api_key("TAVILY_API_KEY")
    if not api_key:
        trace.emit(
            trace.step_event(
                step_id,
                "web_search",
                "error",
                "Web search is unavailable",
                detail="TAVILY_API_KEY is not configured.",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "web_documents": [],
            "web_search_used": True,
            "verification_reason": (
                "TAVILY_API_KEY is not configured, so web search is unavailable."
            ),
        }

    try:
        tool = TavilySearch(max_results=max_results, api_key=api_key)
        response = tool.invoke({"query": question})
        results = response.get("results", []) if isinstance(response, dict) else []
        chunks = _normalize_web_results(results)
        trace.emit(
            trace.step_event(
                step_id,
                "web_search",
                "complete" if chunks else "warning",
                f"{len(chunks)} web results",
                detail=f"Query: {question}",
                data={
                    "query": question,
                    "results": [
                        {
                            "title": chunk.metadata.get("title"),
                            "url": chunk.metadata.get("url"),
                            "score": chunk.metadata.get("score"),
                            "preview": chunk.text[:160],
                            "text": chunk.text,
                        }
                        for chunk in chunks
                    ],
                },
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"web_documents": chunks, "web_search_used": True}
    except Exception as exc:  # noqa: BLE001 - degrade to the local evidence
        trace.emit(
            trace.step_event(
                step_id,
                "web_search",
                "error",
                "Web search failed",
                detail=str(exc),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "web_documents": [],
            "web_search_used": True,
            "verification_reason": f"Web search failed: {exc}",
        }

def _usage(response: Any) -> dict[str, int]:
    """Extract token usage from a chat model response."""
    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        prompt = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)))
        completion = int(usage.get("output_tokens", usage.get("completion_tokens", 0)))
        total = int(usage.get("total_tokens", prompt + completion))
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }

    token_usage = (getattr(response, "response_metadata", None) or {}).get(
        "token_usage", {}
    )
    prompt = int(token_usage.get("prompt_tokens", 0))
    completion = int(token_usage.get("completion_tokens", 0))
    total = int(token_usage.get("total_tokens", prompt + completion))
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def generate_node(state: dict[str, Any]) -> dict[str, Any]:
    """Write an answer from the relevant knowledge-base and web chunks."""
    documents = [
        *list(state.get("relevant_documents") or []),
        *list(state.get("web_documents") or []),
    ]
    attempt = int(state.get("generation_attempts", 0)) + 1
    step_id = f"generate-{attempt}"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "generate", "running", "Writing the answer"))
    if not documents:
        answer = (
            "I couldn't find enough information in the Orrery Labs knowledge base "
            "or the web results to answer that."
        )
        trace.emit(
            trace.step_event(
                step_id,
                "generate",
                "warning",
                "No sources available",
                detail="The assistant declined instead of guessing.",
                iteration=attempt,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {"generation": answer, "sources": [], "generation_attempts": attempt, "retry_note": ""}

    context = build_context(documents)
    question = str(state.get("question", "")).strip()
    retry_note = str(state.get("retry_note") or "").strip()
    user_content = (
        f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\n"
        f"Context:\n{context.text}\n\n"
        f"Question: {question}"
    )
    if retry_note:
        user_content += f"\n\nRetry note: {retry_note}"

    try:
        model = get_language_model(str(state.get("effort") or DEFAULT_EFFORT))
        response = model.invoke(
            [SystemMessage(content=GENERATE_SYSTEM), HumanMessage(content=user_content)]
        )
        answer = _response_text(response).strip() or "I couldn't generate an answer."
        usage = _usage(response)
        trace.emit(
            trace.step_event(
                step_id,
                "generate",
                "complete",
                f"Answer ready · {usage['total_tokens']:,} tokens",
                detail=f"{len(documents)} sources · effort {state.get('effort', DEFAULT_EFFORT)}",
                data={
                    "sources": context.sources,
                    "tokens": usage,
                    "attempt": attempt,
                    "answer_preview": answer[:240],
                },
                iteration=attempt,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "generation": answer,
            "sources": context.sources,
            "generation_attempts": attempt,
            "retry_note": "",
        }
    except Exception as exc:  # noqa: BLE001 - surface the failure and let verify decide
        trace.emit(
            trace.step_event(
                step_id,
                "generate",
                "error",
                "Generation failed",
                detail=str(exc),
                iteration=attempt,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "generation": "I couldn't generate an answer right now.",
            "sources": context.sources,
            "generation_attempts": attempt,
            "verification_reason": f"Generation failed: {exc}",
            "retry_note": "",
        }


def verify_node(state: dict[str, Any]) -> dict[str, Any]:
    """Check whether the answer is grounded and useful."""
    sources = list(state.get("sources") or [])
    attempt = int(state.get("generation_attempts", 1))
    step_id = f"verify-{attempt}"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "verify", "running", "Verifying the answer"))
    if not sources:
        trace.emit(
            trace.step_event(
                step_id,
                "verify",
                "warning",
                "No sources to verify against",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "grounded": None,
            "useful": None,
            "verification_reason": "No sources were available.",
            "retry_note": "",
        }

    source_text = "\n".join(
        f"[{source.get('label')}] {source.get('title')} "
        f"({source.get('location')}): "
        f"{str(source.get('text') or source.get('snippet', ''))[:2000]}"
        for source in sources
    )
    messages = [
        SystemMessage(content=VERIFY_SYSTEM),
        HumanMessage(
            content=(
                f"Question: {state.get('question', '')}\n\n"
                f"Sources:\n{source_text}\n\n"
                f"Answer:\n{state.get('generation', '')}"
            )
        ),
    ]

    try:
        model = get_language_model(VERIFY_EFFORT)
        verdict: Verification = _invoke_structured(model, Verification, messages)
        status = "complete" if verdict.grounded and verdict.useful else "warning"
        trace.emit(
            trace.step_event(
                step_id,
                "verify",
                status,
                f"Grounded: {verdict.grounded} · Useful: {verdict.useful}",
                detail=verdict.reason,
                data={
                    "grounded": verdict.grounded,
                    "useful": verdict.useful,
                    "reason": verdict.reason,
                },
                iteration=attempt,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "grounded": verdict.grounded,
            "useful": verdict.useful,
            "verification_reason": verdict.reason,
            "retry_note": "" if verdict.useful else verdict.reason,
        }
    except Exception as exc:  # noqa: BLE001 - fail open rather than block the answer
        trace.emit(
            trace.step_event(
                step_id,
                "verify",
                "warning",
                "Verifier unavailable; answer not checked",
                detail=str(exc),
                iteration=attempt,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "grounded": None,
            "useful": None,
            "verification_reason": "Verifier unavailable; answer was not checked.",
            "retry_note": "",
        }


def direct_node(state: dict[str, Any]) -> dict[str, Any]:
    """Answer a greeting or meta question without retrieval."""
    question = str(state.get("question", "")).strip()
    step_id = "direct"
    started = time.perf_counter()

    trace.emit(trace.step_event(step_id, "direct", "running", "Answering directly"))
    try:
        model = get_language_model(str(state.get("effort") or DEFAULT_EFFORT))
        response = model.invoke(
            [SystemMessage(content=DIRECT_SYSTEM), HumanMessage(content=question)]
        )
        answer = _response_text(response).strip() or "I can help with that."
        trace.emit(
            trace.step_event(
                step_id,
                "direct",
                "complete",
                "Direct answer",
                detail="No retrieval was needed.",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "generation": answer,
            "sources": [],
            "grounded": True,
            "useful": True,
            "verification_reason": "Direct answer; no retrieval.",
        }
    except Exception as exc:  # noqa: BLE001 - keep the turn recoverable
        trace.emit(
            trace.step_event(
                step_id,
                "direct",
                "error",
                "Direct answer failed",
                detail=str(exc),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        )
        return {
            "generation": "I couldn't answer that right now.",
            "sources": [],
            "grounded": True,
            "useful": True,
            "verification_reason": f"Direct answer failed: {exc}",
        }
