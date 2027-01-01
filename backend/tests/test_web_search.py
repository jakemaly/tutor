import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.guest import current_owner
from app.search_limits import MemorySearchLimits, SearchUnavailable, UnavailableSearchLimits
from app.tools import make_web_search


def no_results(request):
    return httpx.Response(200, json={"results": []})


@pytest.fixture
def search(monkeypatch):
    client = httpx.AsyncClient

    def run(limits, respond=no_results, ids=("1",)):
        requests = []

        def handle(request):
            requests.append(request)
            return respond(request)

        monkeypatch.setattr(
            "app.tools.httpx.AsyncClient",
            lambda **kwargs: client(transport=httpx.MockTransport(handle)),
        )
        graph = StateGraph(MessagesState)
        graph.add_node(
            "tools", ToolNode([make_web_search("test-key", limits)], handle_tool_errors=True)
        )
        graph.add_edge(START, "tools")
        calls = [{"name": "web_search", "args": {"query": "test"}, "id": id} for id in ids]
        messages = [HumanMessage("hi"), AIMessage("", tool_calls=calls)]
        token = current_owner.set("guest-1")
        try:
            result = asyncio.run(graph.compile().ainvoke({"messages": messages}))
        finally:
            current_owner.reset(token)
        return requests, result["messages"][-1]

    return run


def test_request_and_results(search):
    page = {"title": "Example", "publish_date": "2026-01-02", "excerpts": ["hello", "world"]}
    results = [
        {"url": "javascript:alert(1)", "title": "Bad"},
        *[{"url": f"https://example.com/{i // 2}", **page} for i in range(14)],
    ]
    requests, message = search(
        MemorySearchLimits(20, 150), lambda request: httpx.Response(200, json={"results": results})
    )
    assert requests[0].headers["x-api-key"] == "test-key"
    assert json.loads(requests[0].content) == {
        "objective": "test",
        "search_queries": ["test"],
        "mode": "fast",
        "max_chars_total": 5000,
        "advanced_settings": {"max_results": 5},
    }
    assert [s["url"] for s in message.artifact] == [f"https://example.com/{i}" for i in range(5)]
    assert "Example (example.com) [published: 2026-01-02]\nhello world" in message.content


@pytest.mark.parametrize("ids,expected", [(("1", "2", "3"), 1), (("same", "same"), 0)])
def test_one_search_per_answer(search, ids, expected):
    requests, _ = search(MemorySearchLimits(20, 150), ids=ids)
    assert len(requests) == expected


def server_error(request):
    return httpx.Response(500)


def timeout(request):
    raise httpx.TimeoutException("timeout", request=request)


@pytest.mark.parametrize("respond", [server_error, timeout])
def test_failed_request_consumes_allowance(search, respond):
    limits = MemorySearchLimits(per_guest=1, global_limit=10)
    requests, message = search(limits, respond)
    assert len(requests) == 1
    assert message.status == "error"
    assert limits.count("guest-1") is False


def test_unavailable_store_makes_no_request(search):
    requests, message = search(UnavailableSearchLimits())
    assert requests == []
    assert "Answer without searching" in message.content


def test_unavailable_search_logs_cause_type(search, caplog):
    class RaisingLimits:
        def count(self, owner):
            raise SearchUnavailable from psycopg.errors.UndefinedTable("missing")

    search(RaisingLimits())
    assert "UndefinedTable" in caplog.text


def test_limits_and_day_rollover():
    limits = MemorySearchLimits(per_guest=1, global_limit=2)
    assert [limits.count(owner) for owner in ("a", "a", "b", "c")] == [True, False, True, False]
    limits._day = datetime.now(UTC).date() - timedelta(days=1)
    assert limits.count("a") is True


def test_missing_owner_is_refused():
    with pytest.raises(SearchUnavailable):
        MemorySearchLimits(per_guest=1, global_limit=1).count(None)
