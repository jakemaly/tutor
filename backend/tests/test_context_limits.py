import asyncio
from unittest.mock import patch

import httpx
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.compaction import compact_messages
from app.config import Settings
from app.search_limits import MemorySearchLimits, search_owner
from app.tools import make_web_search


def test_parallel_searches_respect_per_turn_limit():
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    client = httpx.AsyncClient
    search = make_web_search("key", MemorySearchLimits(), max_calls=3)
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([search]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    calls = [
        {"name": "web_search", "args": {"query": str(i)}, "id": str(i), "type": "tool_call"}
        for i in range(5)
    ]
    _tok = search_owner.set("test")
    try:
        with patch(
            "app.tools.httpx.AsyncClient",
            side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
        ):
            asyncio.run(
                graph.compile().ainvoke(
                    {"messages": [HumanMessage("Search"), AIMessage("", tool_calls=calls)]}
                )
            )
    finally:
        search_owner.reset(_tok)
    assert len(requests) == 3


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
    graph.add_node("tools", ToolNode([make_web_search("key", MemorySearchLimits())]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    calls = [
        {"name": "web_search", "args": {"query": str(i)}, "id": "same", "type": "tool_call"}
        for i in range(2)
    ]
    _tok = search_owner.set("test")
    try:
        with patch(
            "app.tools.httpx.AsyncClient",
            side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
        ):
            asyncio.run(
                graph.compile().ainvoke(
                    {"messages": [HumanMessage("Search"), AIMessage("", tool_calls=calls)]}
                )
            )
    finally:
        search_owner.reset(_tok)
    assert requests == []
