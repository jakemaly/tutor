import httpx
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from test_chat import FakeListChatModel, configured_settings, guest_client, user_message

from app.main import create_app


class SearchThenAnswerModel(FakeListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        if any(isinstance(message, ToolMessage) for message in messages):
            yield ChatGenerationChunk(message=AIMessageChunk(content="Done"))
        else:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "web_search",
                            "args": {"query": "current math news"},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                )
            )


def post_chat(client):
    return client.post("/api/chat", json={"messages": [user_message("What is new?")]})


def run_chat(monkeypatch, settings_overrides, parallel_calls):
    def respond(request):
        parallel_calls.append(request)
        return httpx.Response(
            200,
            json={
                "search_id": "s1",
                "results": [
                    {
                        "url": "https://example.com/page",
                        "title": "Example",
                        "publish_date": "2026-01-02",
                        "excerpts": ["hello"],
                    }
                ],
                "session_id": "sess",
                "warnings": None,
            },
        )

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.tools.httpx.AsyncClient",
        lambda **kwargs: original_client(transport=httpx.MockTransport(respond)),
    )
    client = guest_client(
        create_app(
            settings=configured_settings(**settings_overrides),
            model=SearchThenAnswerModel(responses=["unused"]),
        )
    )
    return client


def test_chat_searches_once_through_create_app(monkeypatch):
    parallel_calls = []
    client = run_chat(
        monkeypatch,
        {"parallel_api_key": "e2e-key"},
        parallel_calls,
    )
    response = post_chat(client)
    assert response.status_code == 200
    assert len(parallel_calls) == 1
    assert parallel_calls[0].headers["x-api-key"] == "e2e-key"
    assert "Done" in response.text


def test_second_chat_does_not_search_when_guest_limit_is_one(monkeypatch):
    parallel_calls = []
    client = run_chat(
        monkeypatch,
        {"parallel_api_key": "e2e-key", "web_per_guest_daily_limit": 1},
        parallel_calls,
    )
    first = post_chat(client)
    assert first.status_code == 200
    assert "Done" in first.text
    second = post_chat(client)
    assert second.status_code == 200
    assert "Done" in second.text
    assert len(parallel_calls) == 1
