"""Model adapter construction kept separate from the LangGraph workflow."""

# BaseChatModel is the graph's provider-neutral interface; ChatOpenAI speaks the compatible API.
import os
from urllib.parse import urlparse

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import Settings


def is_vercel_model_allowed(settings: Settings) -> bool:
    parsed = urlparse(settings.llm_base_url or "")
    return bool(
        settings.llm_api_key
        and settings.llm_api_key.get_secret_value().strip()
        and (
            settings.llm_model == "socratic-tutor"
            or (parsed.scheme == "https" and parsed.hostname == "openrouter.ai")
        )
    )


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Build a standard Chat Completions client for an OpenAI-compatible URL."""
    if not settings.model_configured:
        raise ValueError("Set LLM_BASE_URL and LLM_MODEL before starting a chat.")

    # SecretStr reveals the key only at the point where the HTTP client needs it.
    api_key = settings.llm_api_key.get_secret_value().strip() if settings.llm_api_key else ""
    if os.environ.get("VERCEL") and not is_vercel_model_allowed(settings):
        raise ValueError(
            "Set LLM_API_KEY and use the socratic-tutor model or an OpenRouter model on Vercel."
        )
    api_key = api_key or "no-api-key"
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=api_key,
        max_retries=0,
        # Ask for counts on the final stream chunk when tracing is configured.
        use_responses_api=False,
        stream_usage=bool(settings.langfuse_public_key and settings.langfuse_secret_key),
        # Streaming is what lets the browser render text before the full answer is complete.
        streaming=True,
        # Bound the cost of a single admitted reply.
        max_tokens=settings.chat_max_output_tokens,
    )
