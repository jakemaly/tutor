import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.tools import make_web_search


@pytest.mark.parametrize(
    "ids,expected", [(("0", "1", "2", "3", "4"), ["0", "1", "2"]), (("same", "same"), [])]
)
def test_searches_per_answer_are_limited(monkeypatch, ids, expected):
    requests = []

    def respond(request):
        requests.append(request.url.params["q"])
        return httpx.Response(200, json={"results": []})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.tools.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(respond)),
    )
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([make_web_search("https://search.invalid", max_calls=3)]))
    graph.add_edge(START, "tools")
    calls = [{"name": "web_search", "args": {"query": id}, "id": id} for id in ids]
    messages = [HumanMessage("Search"), AIMessage("", tool_calls=calls)]
    asyncio.run(graph.compile().ainvoke({"messages": messages}))
    assert sorted(requests) == expected
