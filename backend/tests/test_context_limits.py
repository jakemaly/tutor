import asyncio
from unittest.mock import patch

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.compaction import compact_messages
from app.config import Settings
from app.tools import make_web_search


def test_oversized_source_never_passes_the_budget():
    settings = Settings(_env_file=None, context_budget_tokens=200)
    messages = [
        HumanMessage("source " * 2000, additional_kwargs={"attachment_source": True}),
        HumanMessage("Explain"),
    ]
    result = asyncio.run(
        compact_messages(FakeListChatModel(responses=["summary"]), messages, settings)
    )
    assert count_tokens_approximately(result) <= 200
    assert result[-1].content == "Explain"
    assert any("truncat" in m.text.lower() or "omit" in m.text.lower() for m in result)


def test_oversized_latest_turn_is_rejected():
    settings = Settings(_env_file=None, context_budget_tokens=100)
    with pytest.raises(ValueError, match="(?i)(large|budget|context)"):
        asyncio.run(
            compact_messages(
                FakeListChatModel(responses=["summary"]), [HumanMessage("large " * 1000)], settings
            )
        )


def test_parallel_searches_respect_per_turn_limit():
    requests = []

    def respond(request):
        requests.append(request.url.params["q"])
        return httpx.Response(200, json={"results": []})

    client = httpx.AsyncClient
    search = make_web_search("https://search.invalid", max_calls=3)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([search]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    calls = [
        {"name": "web_search", "args": {"query": str(i)}, "id": str(i), "type": "tool_call"}
        for i in range(5)
    ]
    with patch(
        "app.tools.httpx.AsyncClient",
        side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
    ):
        asyncio.run(
            graph.compile().ainvoke(
                {"messages": [HumanMessage("Search"), AIMessage("", tool_calls=calls)]}
            )
        )
    assert sorted(requests) == ["0", "1", "2"]


def test_compaction_keeps_latest_tool_exchange_together():
    from langchain_core.messages import ToolMessage

    call = {"name": "lookup", "args": {}, "id": "call-1", "type": "tool_call"}
    exchange = [
        HumanMessage("Current question"),
        AIMessage("", tool_calls=[call]),
        ToolMessage("result", tool_call_id="call-1"),
    ]
    messages = [HumanMessage("old " * 1000), AIMessage("old response"), *exchange]
    result = asyncio.run(
        compact_messages(
            FakeListChatModel(responses=["summary"]),
            messages,
            Settings(_env_file=None, context_budget_tokens=150),
        )
    )
    assert result == exchange


def test_duplicate_search_call_ids_do_not_execute():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    client = httpx.AsyncClient
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([make_web_search("https://search.invalid")]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    calls = [
        {"name": "web_search", "args": {"query": str(i)}, "id": "same", "type": "tool_call"}
        for i in range(2)
    ]
    with patch(
        "app.tools.httpx.AsyncClient",
        side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
    ):
        asyncio.run(
            graph.compile().ainvoke(
                {"messages": [HumanMessage("Search"), AIMessage("", tool_calls=calls)]}
            )
        )
    assert requests == []


def test_summary_request_and_compacted_history_fit_budget():
    from pydantic import PrivateAttr

    from app.compaction import estimate_tokens

    class RecordingModel(FakeListChatModel):
        _inputs: list = PrivateAttr(default_factory=list)

        async def ainvoke(self, messages, config=None, **kwargs):
            self._inputs.append(messages)
            return AIMessage("A concise handoff")

    model = RecordingModel(responses=["unused"])
    settings = Settings(_env_file=None, context_budget_tokens=300, compaction_keep_recent=1)
    messages = [HumanMessage("Old " * 2000), AIMessage("Earlier answer"), HumanMessage("Latest")]
    result = asyncio.run(compact_messages(model, messages, settings))
    assert len(model._inputs) == 1
    assert estimate_tokens(model._inputs[0]) <= settings.context_budget_tokens
    assert estimate_tokens(result) <= settings.context_budget_tokens
    assert any("A concise handoff" in message.text for message in result)
    assert result[-1].text == "Latest"
