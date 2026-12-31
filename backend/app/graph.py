"""Small, provider-independent LangGraph chat graph."""

# LangChain supplies the provider-neutral model and messages; LangGraph defines the workflow.
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from openai import APIError

from app.artifacts import ArtifactBackend, ArtifactStore
from app.config import Settings
from app.observability.langfuse import first_model_token, generation, generation_usage
from app.search_limits import SearchLimits, make_search_limits
from app.skills import build_system_prompt, discover_skills, make_load_skill
from app.study_document import make_create_study_document
from app.study_elements import (
    make_present_html_preview,
    make_present_study_element,
    make_present_study_elements,
)
from app.tools import make_web_search
from app.tutor_prompt import END_TOKEN
from app.tutor_prompt import SYSTEM_PROMPT as TUTOR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

SKILLS = discover_skills()
SYSTEM_PROMPT = (
    build_system_prompt(SKILLS, base_prompt=TUTOR_SYSTEM_PROMPT)
    + """

When an attached source supports a claim, copy the exact citation marker shown beside
its page, such as [[cite:S1:2]]. Use only markers shown in the attachment context.
When no attached source supports the claim, omit the citation."""
)
SYSTEM_PROMPT += """

For one flashcard or practice question, call present_study_element. For a requested set
of two or more, call present_study_elements once with all items so they appear together
in a navigable study deck. Use only the supported study element kinds, include correct
option IDs for every question, and add a concise explanation when helpful. Answers are
graded in the card; do not expect or request another learner turn. Call present_html_preview
only when the learner explicitly requests a visual HTML preview; all generated HTML
must go through that isolated preview tool, never into application markup or a markdown
code path."""

BASE_SYSTEM_PROMPT = SYSTEM_PROMPT

# Some providers (for example Groq) check tool arguments against the schema themselves and abort
# the response, so the model never gets LangGraph's usual "fix this and call again" feedback.
MAX_TOOL_CALL_RETRIES = 2
MAX_FEEDBACK_CHARS = 600


def is_tool_call_rejection(error: BaseException) -> bool:
    """True when the provider refused the model's tool call as malformed or off-schema."""
    return isinstance(error, APIError) and (
        getattr(error, "code", None) == "tool_use_failed"
        or "tool call validation failed" in str(error).lower()
    )


WEB_SEARCH_PROMPT = """

You have a web_search tool. When the student's math question depends on recent or current
information, call web_search before answering. Do not add years to your queries, because your
memory of the current date may be out of date; use the dates in the results instead.
Search only once. Do not search a second or third time. When
sources disagree, prefer the newest dated official source. Cite each web-derived
sentence with the exact marker [[web:ID]] at the end of the sentence, using only ids
returned by the tool. Never invent ids or URLs. Do not write a "Sources" section or
raw URLs: the app renders the links from your markers. Example of a correctly cited 
sentence: Python 3.15.2 is the latest release. [[web:ab12cd34]]"""  # noqa: E501


class IncompleteModelStream(Exception):
    pass


def create_graph(
    model: BaseChatModel,
    settings: Settings | None = None,
    artifacts: ArtifactBackend | None = None,
    web_limits: SearchLimits | None = None,
):
    artifacts = artifacts if artifacts is not None else ArtifactStore()
    tools = [
        make_load_skill(SKILLS),
        make_create_study_document(artifacts),
        make_present_study_element(),
        make_present_study_elements(),
        make_present_html_preview(),
    ]
    system_prompt = BASE_SYSTEM_PROMPT
    if settings is not None and settings.parallel_api_key:
        limits = web_limits if web_limits is not None else make_search_limits(settings)
        tools.insert(
            0,
            make_web_search(
                settings.parallel_api_key.get_secret_value(),
                limits,
                timeout=settings.web_tool_timeout_s,
                max_results=settings.web_search_max_results,
                max_calls=settings.web_max_calls_per_answer,
            ),
        )
        system_prompt += WEB_SEARCH_PROMPT

    # vLLM ends the stream before the training marker reaches the browser.
    stop = [END_TOKEN]
    tutor = model.bind_tools(tools, stop=stop) if tools else model.bind(stop=stop)
    chat_chain = (
        ChatPromptTemplate.from_messages(
            [
                # Keep system text literal and put the student's problem in the message list.
                SystemMessage(content=system_prompt),
                MessagesPlaceholder("messages"),
            ]
        )
        | tutor
    )

    async def chat(state: MessagesState) -> dict[str, list[BaseMessage]]:
        """Stream one assistant reply and return it as the graph's new message."""
        feedback = []
        for attempt in range(MAX_TOOL_CALL_RETRIES + 1):
            messages = [*state["messages"], *feedback]
            # Stream the chain so the API can forward tokens before the full reply is ready.
            response = None
            seen_token = False
            finish_reasons = []
            try:
                # One Langfuse generation per model call, so each retry is traced separately.
                with generation(settings.llm_model if settings else None) as observation:
                    async for chunk in chat_chain.astream({"messages": messages}):
                        if not seen_token and chunk.content:
                            first_model_token(observation)
                            seen_token = True
                        reason = (getattr(chunk, "response_metadata", None) or {}).get(
                            "finish_reason"
                        )
                        if reason is not None:
                            finish_reasons.append(reason)
                        # LangGraph stores one final assistant message; merge each delta into it.
                        response = chunk if response is None else response + chunk
                    if isinstance(model, ChatOpenAI) and (
                        not finish_reasons
                        or any(
                            reason not in {"stop", "tool_calls", "function_call"}
                            for reason in finish_reasons
                        )
                    ):
                        logger.warning(
                            "Unexpected finish_reason %s for model %s",
                            finish_reasons,
                            model.model_name,
                        )
                        raise IncompleteModelStream(finish_reasons)
                    if response is not None:
                        generation_usage(observation, response.usage_metadata)
            except APIError as error:
                if attempt == MAX_TOOL_CALL_RETRIES or not is_tool_call_rejection(error):
                    raise
                # Retry with the provider's complaint, for this attempt only: it is not saved
                # in the conversation state.
                feedback = [
                    HumanMessage(
                        content=(
                            f"Your last tool call was rejected: {str(error)[:MAX_FEEDBACK_CHARS]}\n"
                            "Call the tool again. Every argument is required, and nested "
                            "arguments such as `guide` must be JSON objects, never strings."
                        )
                    ),
                ]
                continue
            return {"messages": [response] if response is not None else []}
        raise AssertionError("unreachable: the last attempt returns or raises")

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat)
    graph.add_edge(START, "chat")
    if tools:
        graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
        graph.add_conditional_edges("chat", tools_condition)
        graph.add_edge("tools", "chat")
    else:
        graph.add_edge("chat", END)
    # Bound repeated tool requests if a model fails to move on to its answer.
    return graph.compile().with_config({"recursion_limit": 12})
