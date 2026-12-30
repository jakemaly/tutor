import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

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


class ContextTooLargeError(ValueError):
    pass


def estimate_tokens(messages, **kwargs):
    return count_tokens_approximately(messages, tokens_per_image=2048, **kwargs)


def _is_source(message: BaseMessage) -> bool:
    return message.additional_kwargs.get("attachment_source") is True


async def _bounded_messages(messages: list[BaseMessage], settings: Settings) -> list[BaseMessage]:
    budget = settings.context_budget_tokens
    if budget <= 0:
        raise ContextTooLargeError("The context budget is too small for this request.")
    if estimate_tokens(messages) <= budget:
        return messages

    sources = [message for message in messages if _is_source(message)]
    turns: list[list[BaseMessage]] = []
    for message in messages:
        if _is_source(message):
            continue
        if isinstance(message, HumanMessage) or not turns:
            turns.append([])
        turns[-1].append(message)

    recent = turns[-1] if turns else []
    if estimate_tokens(recent) > budget:
        raise ContextTooLargeError(
            "This turn is too large for the context budget. Send a shorter message or excerpt."
        )

    kept_sources = []
    omitted = False
    for source in sources:
        if estimate_tokens([*kept_sources, source, *recent]) <= budget:
            kept_sources.append(source)
        else:
            omitted = True
    if omitted:
        notice = HumanMessage(
            "An attached source was omitted because the context is too large. "
            "Ask the learner for a smaller excerpt.",
            additional_kwargs={"attachment_source": True},
        )
        while kept_sources and estimate_tokens([*kept_sources, notice, *recent]) > budget:
            kept_sources.pop()
        if estimate_tokens([*kept_sources, notice, *recent]) > budget:
            raise ContextTooLargeError(
                "The attached source exceeds the context budget. Send a shorter excerpt."
            )
        kept_sources.append(notice)

    result = recent
    for turn in reversed(turns[:-1]):
        candidate = [*turn, *result]
        if estimate_tokens([*kept_sources, *candidate]) > budget:
            break
        result = candidate
    return [*kept_sources, *result]


async def compact_messages(
    model: BaseChatModel, messages: list[BaseMessage], settings: Settings
) -> list[BaseMessage]:
    budget = settings.context_budget_tokens
    if budget <= 0:
        raise ContextTooLargeError("The context budget is too small for this request.")
    if estimate_tokens(messages) <= budget:
        return messages

    sources = [message for message in messages if _is_source(message)]
    conversation = [message for message in messages if not _is_source(message)]
    split = _split_index(conversation, settings.compaction_keep_recent)
    if split == 0:
        return await _bounded_messages(messages, settings)
    older, recent = conversation[:split], conversation[split:]
    prompt = SystemMessage(HANDOFF_PROMPT)
    transcript = _transcript(older)
    if estimate_tokens([prompt, HumanMessage("")]) > budget:
        return await _bounded_messages(messages, settings)
    low, high = 0, len(transcript)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens([prompt, HumanMessage(transcript[-middle:])]) <= budget:
            low = middle
        else:
            high = middle - 1
    try:
        summary = await model.ainvoke(
            [prompt, HumanMessage(transcript[-low:] if low else "")],
            config={"tags": ["nostream"]},
        )
        handoff = HumanMessage(f"{HANDOFF_LABEL}\n\n{summary.text}")
        return await _bounded_messages([*sources, handoff, *recent], settings)
    except ContextTooLargeError:
        return await _bounded_messages(messages, settings)
    except Exception:
        logger.warning("Context compaction failed; trimming history instead", exc_info=True)
        return await _bounded_messages(messages, settings)
