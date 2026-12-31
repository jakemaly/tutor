import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.search_limits import MemorySearchLimits, UnavailableSearchLimits, search_owner
from app.tools import make_web_search


def invoke(limits, respond=None, max_calls=1, max_results=5, api_key="test-key"):
    calls = []
    if respond is None:

        def respond(request):
            calls.append(request)
            return httpx.Response(
                200,
                json={
                    "search_id": "s1",
                    "results": [
                        {
                            "url": "https://example.com/page",
                            "title": "Example",
                            "publish_date": "2026-01-02",
                            "excerpts": ["hello", "world"],
                        }
                    ],
                    "session_id": "sess",
                    "warnings": None,
                },
            )
    else:
        handler = respond

        def counting(request):
            calls.append(request)
            return handler(request)

        respond = counting
    client = httpx.AsyncClient
    graph = StateGraph(MessagesState)
    graph.add_node(
        "tools",
        ToolNode(
            [make_web_search(api_key, limits, max_calls=max_calls, max_results=max_results)],
            handle_tool_errors=True,
        ),
    )
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    token = search_owner.set("guest-1")
    try:
        with patch(
            "app.tools.httpx.AsyncClient",
            side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
        ):
            asyncio.run(
                graph.compile().ainvoke(
                    {
                        "messages": [
                            HumanMessage("hi"),
                            AIMessage(
                                "",
                                tool_calls=[
                                    {
                                        "name": "web_search",
                                        "args": {"query": "test"},
                                        "id": "1",
                                        "type": "tool_call",
                                    }
                                ],
                            ),
                        ]
                    }
                )
            )
    finally:
        search_owner.reset(token)
    return calls


def test_request_body_and_header():
    calls = invoke(MemorySearchLimits())
    assert len(calls) == 1
    assert calls[0].headers["x-api-key"] == "test-key"
    assert json.loads(calls[0].content) == {
        "objective": "test",
        "search_queries": ["test"],
        "mode": "fast",
        "max_chars_total": 5000,
        "advanced_settings": {"max_results": 5},
    }


def test_per_answer_cap_one():
    client = httpx.AsyncClient
    graph = StateGraph(MessagesState)
    graph.add_node(
        "tools",
        ToolNode(
            [make_web_search("k", MemorySearchLimits(), max_calls=1)], handle_tool_errors=True
        ),
    )
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    seen = []

    def counting(request):
        seen.append(request)
        return httpx.Response(200, json={"results": []})

    token = search_owner.set("guest-1")
    try:
        with patch(
            "app.tools.httpx.AsyncClient",
            side_effect=lambda **kw: client(transport=httpx.MockTransport(counting)),
        ):
            asyncio.run(
                graph.compile().ainvoke(
                    {
                        "messages": [
                            HumanMessage("hi"),
                            AIMessage(
                                "",
                                tool_calls=[
                                    {
                                        "name": "web_search",
                                        "args": {"query": str(i)},
                                        "id": str(i),
                                        "type": "tool_call",
                                    }
                                    for i in range(3)
                                ],
                            ),
                        ]
                    }
                )
            )
    finally:
        search_owner.reset(token)
    assert len(seen) == 1


def test_failed_request_counts_and_limits():
    limits = MemorySearchLimits(per_guest=1, global_limit=1)
    assert limits.count("g") is True
    assert limits.count("g") is False
    assert limits.count("other") is False


def test_500_response_consumes_allowance():
    limits = MemorySearchLimits(per_guest=1, global_limit=10)
    invoke(limits, respond=lambda request: httpx.Response(500))
    assert limits.count("guest-1") is False


def test_timeout_consumes_allowance():
    limits = MemorySearchLimits(per_guest=1, global_limit=10)

    def timeout(request):
        raise httpx.TimeoutException("timeout", request=request)

    invoke(limits, respond=timeout)
    assert limits.count("guest-1") is False


def test_401_response_does_not_expose_key(caplog):
    import logging

    def respond(request):
        return httpx.Response(401)

    client = httpx.AsyncClient
    graph = StateGraph(MessagesState)
    graph.add_node(
        "tools",
        ToolNode([make_web_search("secret-key", MemorySearchLimits())], handle_tool_errors=True),
    )
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    token = search_owner.set("guest-1")
    try:
        with caplog.at_level(logging.WARNING):
            with patch(
                "app.tools.httpx.AsyncClient",
                side_effect=lambda **kw: client(transport=httpx.MockTransport(respond)),
            ):
                result = asyncio.run(
                    graph.compile().ainvoke(
                        {
                            "messages": [
                                HumanMessage("hi"),
                                AIMessage(
                                    "",
                                    tool_calls=[
                                        {
                                            "name": "web_search",
                                            "args": {"query": "test"},
                                            "id": "1",
                                            "type": "tool_call",
                                        }
                                    ],
                                ),
                            ]
                        }
                    )
                )
    finally:
        search_owner.reset(token)
    assert "secret-key" not in str(result)
    assert "secret-key" not in caplog.text


def test_unavailable_search_logs_cause_type(caplog):
    import logging

    import psycopg

    from app.search_limits import SearchUnavailable

    class RaisingLimits:
        def count(self, owner):
            try:
                raise psycopg.errors.UndefinedTable("missing")
            except psycopg.Error as error:
                raise SearchUnavailable from error

    graph = StateGraph(MessagesState)
    graph.add_node(
        "tools",
        ToolNode([make_web_search("secret-key", RaisingLimits())], handle_tool_errors=True),
    )
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    token = search_owner.set("guest-1")
    try:
        with caplog.at_level(logging.WARNING):
            asyncio.run(
                graph.compile().ainvoke(
                    {
                        "messages": [
                            HumanMessage("hi"),
                            AIMessage(
                                "",
                                tool_calls=[
                                    {
                                        "name": "web_search",
                                        "args": {"query": "test"},
                                        "id": "1",
                                        "type": "tool_call",
                                    }
                                ],
                            ),
                        ]
                    }
                )
            )
    finally:
        search_owner.reset(token)
    assert "UndefinedTable" in caplog.text
    assert "secret-key" not in caplog.text


def test_web_limits_above_max_rejected():
    import pytest
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, web_max_calls_per_answer=2)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, web_search_max_results=6)


def test_unavailable_store_no_request():
    assert invoke(UnavailableSearchLimits()) == []


def test_day_rollover():
    limits = MemorySearchLimits(per_guest=1, global_limit=10)
    assert limits.count("g") is True
    assert limits.count("g") is False
    limits._day = datetime.now(UTC).date() - timedelta(days=1)
    assert limits.count("g") is True
