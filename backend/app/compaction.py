from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.config import Settings


class ContextTooLargeError(ValueError):
    pass


def estimate_tokens(messages, **kwargs):
    return count_tokens_approximately(messages, tokens_per_image=2048, **kwargs)


def _is_source(message: BaseMessage) -> bool:
    return message.additional_kwargs.get("attachment_source") is True


async def compact_messages(messages: list[BaseMessage], settings: Settings) -> list[BaseMessage]:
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
