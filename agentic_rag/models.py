"""GPT-6 Luna and embedding model construction."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import EMBEDDING_MODEL, get_api_key

MODEL_LABEL = "GPT-6 Luna"
MODEL_ID = "gpt-6-luna"
EFFORT_LEVELS = ("None", "Low", "Medium", "High")
DEFAULT_EFFORT = "Low"
LLM_MAX_COMPLETION_TOKENS = 8192

ROUTER_EFFORT = "None"
GRADER_EFFORT = "None"
CONDENSE_EFFORT = "None"
VERIFY_EFFORT = "None"
REWRITE_EFFORT = "Low"


class MissingAPIKeyError(Exception):
    """Raised when a provider API key is not configured."""


def _openai_key() -> str:
    api_key = get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not configured. Add it to your .env file or "
            "Streamlit secrets, then restart the app."
        )
    return api_key


def build_language_model(effort_label: str) -> BaseChatModel:
    """Build GPT-6 Luna with the chosen reasoning effort."""
    if effort_label not in EFFORT_LEVELS:
        raise ValueError(
            f"Unsupported effort '{effort_label}'. Choose one of: "
            f"{', '.join(EFFORT_LEVELS)}."
        )

    return ChatOpenAI(
        model=MODEL_ID,
        api_key=_openai_key(),
        max_completion_tokens=LLM_MAX_COMPLETION_TOKENS,
        reasoning_effort=effort_label.lower(),
    )


def build_embeddings() -> OpenAIEmbeddings:
    """Build the OpenAI embedding client."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=_openai_key())
