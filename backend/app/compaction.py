"""Request-scoped context compaction for long tutoring chats."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from app.config import Settings

logger = logging.getLogger(__name__)

HANDOFF_PROMPT = """You are summarizing the earlier part of a tutoring chat so another tutor \
can continue it. Do not answer the learner. Write a concise handoff with these headings:

Goal: what the learner is trying to learn or solve.
Attempts: what the learner tried and what went right or wrong.
Misconceptions: errors or confusions the learner has shown.
Already revealed: hints, steps, or answers the tutor has already given (be exact, so the \
next tutor does not give away more than intended).
Open question: what the learner is currently stuck on.
Sources: attachments or links that were discussed.

Write "none" under a heading if nothing applies."""

HANDOFF_LABEL = "Summary of the earlier conversation (for context only; not shown to the learner):"


def _split_index(messages: list[BaseMessage], keep_recent: int) -> int:
    """Return where the verbatim tail starts: a user message, never inside a tool exchange."""
    start = max(len(messages) - keep_recent, 0)
    while start > 0 and not isinstance(messages[start], HumanMessage):
        start -= 1
    return start


def _transcript(messages: list[BaseMessage]) -> str:
    """Render older turns as plain text for the summarizer."""
    lines = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "Learner"
        elif isinstance(message, ToolMessage):
            role = f"Tool ({message.name})"
        elif isinstance(message, AIMessage):
            role = "Tutor"
        else:
            role = "System"
        if message.text.strip():
            lines.append(f"{role}: {message.text}")
    return "\n\n".join(lines)


def _trim(messages: list[BaseMessage], budget: int) -> list[BaseMessage]:
    """Fallback: keep the newest messages that fit, starting on a user turn."""
    if budget <= 0:
        return messages[_split_index(messages, 1) :]
    trimmed = trim_messages(
        messages,
        max_tokens=budget,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    # Always send at least the latest user turn, even if it alone exceeds the budget.
    return trimmed or messages[_split_index(messages, 1) :]


def _is_source_context(message: BaseMessage) -> bool:
    return message.additional_kwargs.get("attachment_source") is True


async def compact_messages(
    model: BaseChatModel, messages: list[BaseMessage], settings: Settings
) -> list[BaseMessage]:
    """Summarize older turns when the history exceeds the budget; keep recent turns verbatim."""
    budget = settings.context_budget_tokens
    if budget <= 0 or count_tokens_approximately(messages) <= budget:
        return messages

    source_context = [message for message in messages if _is_source_context(message)]
    conversation = [message for message in messages if not _is_source_context(message)]
    if not conversation:
        return source_context

    conversation_budget = max(0, budget - count_tokens_approximately(source_context))
    split = _split_index(conversation, settings.compaction_keep_recent)
    if split == 0:
        return [*source_context, *_trim(conversation, conversation_budget)]

    older, recent = conversation[:split], conversation[split:]
    try:
        # A plain call outside the graph, so the summary is never streamed to the learner.
        summary = await model.ainvoke(
            [SystemMessage(HANDOFF_PROMPT), HumanMessage(_transcript(older))]
        )
    except Exception:
        logger.warning("Context compaction failed; trimming history instead", exc_info=True)
        return [*source_context, *_trim(conversation, conversation_budget)]

    handoff = HumanMessage(f"{HANDOFF_LABEL}\n\n{summary.text}")
    return [handoff, *source_context, *recent]
