"""Optional follow-up prompts suggested after a tutor reply."""

import json
import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

SUGGESTION_TOOL = "suggest_next_prompts"
MAX_SUGGESTIONS = 3
MAX_SUGGESTION_CHARS = 80

SUGGESTION_PROMPT = """You suggest what a learner might say next to their tutor.
Given the learner's latest message and the tutor's reply, write up to three short follow-up \
messages written as the learner, each pointing to a useful next step (try the next step, \
ask for a hint, check an answer, practice a similar problem). Never include the answer.
Return only a JSON array of strings, for example ["Give me a hint", "Check my answer"].
Return [] if no follow-up would help, such as for greetings or a finished conversation."""


def _parse(text: str) -> list[str]:
    """Read a JSON array of strings from the model output; anything else means no suggestions."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    prompts = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    prompts = [p for p in prompts if len(p) <= MAX_SUGGESTION_CHARS]
    return list(dict.fromkeys(prompts))[:MAX_SUGGESTIONS]


async def suggest_next_prompts(
    model: BaseChatModel, messages: list[BaseMessage], reply: str
) -> list[str]:
    """Ask the model for up to three follow-ups; return [] on any failure."""
    latest = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if latest is None or not reply.strip():
        return []
    try:
        # A plain call outside the graph, so it is never streamed into the reply text.
        result = await model.ainvoke(
            [
                SystemMessage(SUGGESTION_PROMPT),
                HumanMessage(f"Learner: {latest.text}\n\nTutor: {reply}"),
            ]
        )
    except Exception:
        logger.warning("Suggested prompts failed; continuing without them", exc_info=True)
        return []
    return _parse(result.text)
