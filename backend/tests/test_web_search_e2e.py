import httpx
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from test_chat import FakeListChatModel, configured_settings, guest_client, user_message

from app.main import create_app


class SearchThenAnswerModel(FakeListChatModel):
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


def test_second_chat_does_not_search_when_guest_limit_is_one(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": []})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "app.tools.httpx.AsyncClient",
        lambda **kwargs: original_client(transport=httpx.MockTransport(respond)),
    )
    settings = configured_settings(parallel_api_key="e2e-key", web_per_guest_daily_limit=1)
    client = guest_client(create_app(settings, model=SearchThenAnswerModel(responses=["unused"])))
    for _ in range(2):
        response = client.post("/api/chat", json={"messages": [user_message("What is new?")]})
        assert response.status_code == 200
        assert "Done" in response.text
        assert [request.headers["x-api-key"] for request in requests] == ["e2e-key"]


def test_markers_are_hidden_when_the_search_returned_nothing(monkeypatch):
    class CitingModel(SearchThenAnswerModel):
        async def _astream(self, messages, **kwargs):
            async for chunk in super()._astream(messages, **kwargs):
                if chunk.message.content:
                    chunk.message.content = "Done. [[web:ab12cd34]]"
                yield chunk

    original_client = httpx.AsyncClient
    respond = httpx.MockTransport(lambda request: httpx.Response(200, json={"results": []}))
    monkeypatch.setattr(
        "app.tools.httpx.AsyncClient", lambda **kwargs: original_client(transport=respond)
    )
    settings = configured_settings(parallel_api_key="e2e-key")
    client = guest_client(create_app(settings, model=CitingModel(responses=["unused"])))
    response = client.post("/api/chat", json={"messages": [user_message("What is new?")]})
    assert "Done." in response.text
    assert "[[web:" not in response.text
