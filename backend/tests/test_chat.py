"""End-to-end checks for the FastAPI, LangGraph, and assistant-ui stream bridge."""

# asyncio drives async graph calls; json decodes the line-based streaming protocol in assertions.
import asyncio
import io
import json
import logging
import runpy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

# pytest and httpx test routes and emulate the model endpoint without a network.
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel as BaseFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import ToolException, tool
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr
from pypdf import PdfWriter

from app.attachment_store import MemoryAttachments
from app.compaction import compact_messages
from app.config import Settings
from app.documents import UploadedSource, create_source
from app.graph import BASE_SYSTEM_PROMPT, create_graph
from app.main import (
    ChatRequest,
    _citation_link,
    _deadline_events,
    _messages_for_graph,
    create_app,
)
from app.models import create_chat_model


class FakeListChatModel(BaseFakeChatModel):
    """Text-only fixture that accepts tool binding; tool calls use HTTP fixtures below."""

    def bind_tools(self, tools, **kwargs):
        return self


def configured_settings(**overrides: object) -> Settings:
    """Create endpoint settings without reading a developer's local .env file."""
    defaults: dict[str, object] = {
        "llm_base_url": "https://example.invalid/v1",
        "llm_model": "test-model",
        "suggested_prompts_enabled": False,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def user_message(text: str) -> dict[str, object]:
    """Build a user message in the text-part format sent by assistant-ui."""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def guest_client(app, **kwargs) -> TestClient:
    """A browser that has opened the app, so it holds the signed guest credential chat requires."""
    client = TestClient(app, **kwargs)
    assert client.get("/api/session").status_code == 204
    return client


def guest_owner_key(client: TestClient) -> str:
    """The owner key the server derives from this browser's guest token."""
    token = client.cookies["tutor_guest"].split(".")[1]
    return sha256(token.encode()).hexdigest()


class RecordingFakeChatModel(FakeListChatModel):
    """Fake streaming model that records the history sent to the model."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    async def _astream(self, messages, **kwargs):
        """Remember the complete model input, then retain the fake model's chunk behavior."""
        self._seen_messages.append(list(messages))
        async for chunk in super()._astream(messages, **kwargs):
            yield chunk


class CancellableFakeChatModel(FakeListChatModel):
    """Fake model for checking that a closed response cancels model streaming."""

    _was_cancelled: bool = PrivateAttr(default=False)

    async def _astream(self, messages, **kwargs):
        """Mark cleanup when closing the response interrupts the model's async generator."""
        try:
            async for chunk in super()._astream(messages, **kwargs):
                yield chunk
        finally:
            self._was_cancelled = True


class StaticEventStream(httpx.AsyncByteStream):
    """Small OpenAI-compatible SSE response split across transport chunks."""

    def __init__(self, events: list[str]) -> None:
        """Save SSE frames that the fake HTTP response will yield in separate chunks."""
        self.events = events

    async def __aiter__(self):
        """Encode each event independently to exercise incremental HTTP streaming."""
        for event in self.events:
            yield event.encode()

    async def aclose(self) -> None:
        """Satisfy httpx's async stream interface; this static fixture owns no resources."""
        return None


def test_health_reports_configuration_without_disclosing_it() -> None:
    """Health is available and reveals configured status without returning endpoint details."""
    client = guest_client(create_app(settings=configured_settings()))

    response = client.get("/api/health")

    assert response.json() == {"status": "ok", "model_configured": True}
    assert "example.invalid" not in response.text


def test_missing_configuration_keeps_health_available_and_chat_actionable(monkeypatch) -> None:
    """An unconfigured app stays inspectable and tells chat callers what to configure."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    client = guest_client(create_app(settings=Settings(_env_file=None)))

    assert client.get("/api/health").json() == {
        "status": "ok",
        "model_configured": False,
    }
    response = client.post("/api/chat", json={"messages": [user_message("Hi")]})

    assert response.status_code == 503
    assert "LLM_BASE_URL and LLM_MODEL" in response.json()["detail"]


def test_streams_incremental_text_and_uses_the_full_supplied_history() -> None:
    """The bridge streams deltas and forwards prior turns while dropping the empty run stub."""
    model = RecordingFakeChatModel(responses=["Hello from the model."])
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post(
        "/api/chat",
        json={
            "messages": [
                user_message("First turn"),
                {"role": "assistant", "content": [{"type": "text", "text": "Prior answer"}]},
                user_message("Second turn"),
                {"role": "assistant", "content": []},
            ]
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "Hello from the model."
    assert len(deltas) > 1
    history = model._seen_messages[0]
    assert [message.content for message in history] == [
        BASE_SYSTEM_PROMPT,
        "First turn",
        "Prior answer",
        "Second turn",
    ]


def test_study_question_and_submitted_answer_are_preserved_in_model_history() -> None:
    """The next turn receives the study prompt, key, and learner's selected answer."""
    messages = _messages_for_graph(
        [
            user_message("Quiz me on photosynthesis."),
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Choose an answer."},
                    {
                        "type": "tool-call",
                        "toolCallId": "study-1",
                        "toolName": "present_study_element",
                        "input": {
                            "kind": "mcq",
                            "question": "Where does photosynthesis occur?",
                            "options": [
                                {"id": "a", "label": "Chloroplast"},
                                {"id": "b", "label": "Mitochondrion"},
                            ],
                            "correct_option_ids": ["a"],
                            "explanation": "Photosynthesis takes place in chloroplasts.",
                        },
                        "unstable_interactions": {
                            "entries": [
                                {
                                    "type": "action",
                                    "occurredAt": 1,
                                    "payload": {
                                        "study_element_index": 0,
                                        "selected_option_ids": ["b"],
                                    },
                                }
                            ]
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "content": [
                    {
                        "type": "tool-result",
                        "toolCallId": "study-1",
                        "toolName": "present_study_element",
                        "output": {"type": "json", "value": {"presented": True}},
                    }
                ],
            },
            user_message("Why is B correct?"),
        ]
    )

    history = "\n".join(str(message.content) for message in messages)
    assert "Where does photosynthesis occur?" in history
    assert "Correct answer: Chloroplast" in history
    assert "Explanation: Photosynthesis takes place in chloroplasts." in history
    assert "Selected answers: Mitochondrion" in history
    assert "Result: incorrect." in history
    assert messages[-1].content == "Why is B correct?"


def test_chat_completes_with_a_recorded_study_answer_in_history() -> None:
    """Replaying a submitted study response through the chat endpoint still streams a reply."""
    model = RecordingFakeChatModel(responses=["Because the discriminant is positive."])
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post(
        "/api/chat",
        json={
            "messages": [
                user_message("Quiz me on the quadratic formula."),
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "toolCallId": "quadratic-1",
                            "toolName": "present_study_element",
                            "input": {
                                "kind": "mcq",
                                "question": "Which discriminant gives two real roots?",
                                "options": [
                                    {"id": "a", "label": "b² - 4ac > 0"},
                                    {"id": "b", "label": "b² - 4ac < 0"},
                                ],
                                "correct_option_ids": ["a"],
                            },
                            "unstable_interactions": {
                                "entries": [
                                    {
                                        "type": "action",
                                        "occurredAt": 1,
                                        "payload": {
                                            "study_element_index": 0,
                                            "selected_option_ids": ["b"],
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                },
                user_message("Why is B correct?"),
                {"role": "assistant", "content": []},
            ]
        },
    )

    assert response.status_code == 200
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "Because the discriminant is positive."
    history = "\n".join(str(message.content) for message in model._seen_messages[0])
    assert "Which discriminant gives two real roots?" in history
    assert "Selected answers: b² - 4ac < 0" in history
    assert "Result: incorrect." in history


def test_empty_assistant_placeholder_is_removed_but_nonempty_history_is_kept() -> None:
    """Only assistant-ui's empty final placeholder is removed from the supplied history."""
    messages = _messages_for_graph(
        [
            user_message("Question"),
            {"role": "assistant", "content": [{"type": "text", "text": "Earlier reply"}]},
            {"role": "assistant", "content": []},
        ]
    )

    assert [message.content for message in messages] == ["Question", "Earlier reply"]


def test_conversations_are_independent_when_each_request_supplies_its_history() -> None:
    """Separate requests use their own browser-supplied histories rather than server memory."""
    model = FakeListChatModel(responses=["First answer", "Other conversation"])
    client = guest_client(create_app(settings=configured_settings(), model=model))

    first = client.post("/api/chat", json={"messages": [user_message("A")]})
    second = client.post("/api/chat", json={"messages": [user_message("B")]})

    first_deltas = [
        json.loads(line[2:]) for line in first.text.splitlines() if line.startswith("0:")
    ]
    second_deltas = [
        json.loads(line[2:]) for line in second.text.splitlines() if line.startswith("0:")
    ]
    assert "".join(first_deltas) == "First answer"
    assert "".join(second_deltas) == "Other conversation"


def test_incognito_chat_streams_without_creating_thread() -> None:
    model = FakeListChatModel(responses=["Incognito answer"])
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post(
        "/api/chat", json={"messages": [user_message("Secret")], "incognito": True}
    )
    assert response.status_code == 200
    assert client.get("/api/threads").json() == {"threads": []}


def test_incognito_chat_passes_no_tracer(monkeypatch) -> None:
    from contextlib import contextmanager

    calls: list[object] = []

    @contextmanager
    def fake_chat_turn(tracer, thread_id):
        calls.append(tracer)
        yield None

    monkeypatch.setattr("app.main.chat_turn", fake_chat_turn)

    class FakeTracer:
        def flush(self) -> None:
            pass

    monkeypatch.setattr("app.main.create_tracer", lambda settings: FakeTracer())
    model = FakeListChatModel(responses=["Incognito answer"])
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post(
        "/api/chat", json={"messages": [user_message("Secret")], "incognito": True}
    )
    assert response.status_code == 200
    assert calls == [None]


def test_incognito_with_thread_id_is_rejected() -> None:
    client = guest_client(
        create_app(
            settings=configured_settings(),
            model=FakeListChatModel(responses=["unused"]),
        )
    )
    response = client.post(
        "/api/chat",
        json={
            "messages": [user_message("Hi")],
            "incognito": True,
            "thread_id": str(uuid4()),
        },
    )
    assert response.status_code == 422


def test_rejects_non_text_parts_and_unsupported_roles() -> None:
    """The text-only API rejects image/file content and roles the graph cannot represent."""
    client = guest_client(
        create_app(
            settings=configured_settings(),
            model=FakeListChatModel(responses=["unused"]),
        )
    )

    image = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": [{"type": "file", "data": "x"}]}]},
    )
    tool = client.post("/api/chat", json={"messages": [{"role": "tool", "content": "x"}]})

    assert image.status_code == 422
    assert tool.status_code == 422


def test_uploads_serves_and_removes_validated_image_source() -> None:
    """An uploaded source is addressable by ID and removal invalidates its link."""
    client = guest_client(create_app(settings=configured_settings()))
    source_id = str(uuid4())
    png = (Path(__file__).parent / "fixtures/tiny.png").read_bytes()

    upload = client.put(
        f"/api/attachments/{source_id}",
        content=png,
        headers={"content-type": "image/png", "x-file-name": "notes%20page.png"},
    )

    assert upload.status_code == 200
    assert upload.json() == {
        "id": source_id,
        "filename": "notes page.png",
        "mediaType": "image/png",
        "pageCount": 1,
    }
    served = client.get(f"/api/attachments/{source_id}?page=1")
    assert served.content == png
    assert served.headers["content-type"] == "image/png"
    assert client.get(f"/api/attachments/{source_id}?page=2").status_code == 404
    assert client.delete(f"/api/attachments/{source_id}").status_code == 204
    assert client.get(f"/api/attachments/{source_id}").status_code == 404


def test_attachment_is_available_to_apps_using_the_same_store() -> None:
    store = MemoryAttachments()
    settings = configured_settings(guest_session_secret="a" * 32)
    first = guest_client(create_app(settings=settings, attachment_store=store))
    source_id = str(uuid4())
    png = (Path(__file__).parent / "fixtures/tiny.png").read_bytes()
    assert (
        first.put(
            f"/api/attachments/{source_id}",
            content=png,
            headers={"content-type": "image/png", "x-file-name": "image.png"},
        ).status_code
        == 200
    )
    second = guest_client(
        create_app(settings=settings, attachment_store=store), cookies=first.cookies
    )
    assert second.get(f"/api/attachments/{source_id}").content == png
    assert second.delete(f"/api/attachments/{source_id}").status_code == 204
    assert first.get(f"/api/attachments/{source_id}").status_code == 404


def test_vercel_rejects_uploads_without_shared_storage(monkeypatch) -> None:
    monkeypatch.setenv("VERCEL", "1")
    client = guest_client(create_app(settings=configured_settings(guest_session_secret="a" * 32)))
    response = client.put(
        f"/api/attachments/{uuid4()}",
        content=(Path(__file__).parent / "fixtures/tiny.png").read_bytes(),
        headers={"content-type": "image/png", "x-file-name": "image.png"},
    )
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_upload_rejects_when_aggregate_attachment_storage_is_full() -> None:
    png = (Path(__file__).parent / "fixtures/tiny.png").read_bytes()
    store = MemoryAttachments(max_bytes=len(png) + 1)
    client = guest_client(create_app(settings=configured_settings(), attachment_store=store))
    headers = {"content-type": "image/png", "x-file-name": "image.png"}
    first = client.put(f"/api/attachments/{uuid4()}", content=png, headers=headers)
    second = client.put(f"/api/attachments/{uuid4()}", content=png, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 413


def test_upload_rejects_mismatched_mime_type_and_file_signature() -> None:
    """Client-provided content types do not bypass the file signature check."""
    client = guest_client(create_app(settings=configured_settings()))

    response = client.put(
        f"/api/attachments/{uuid4()}",
        content=b"not a png",
        headers={"content-type": "image/png", "x-file-name": "image.png"},
    )

    assert response.status_code == 422
    assert "contents do not match" in response.json()["detail"]


def test_chat_resolves_uploaded_image_and_validates_citation_pages() -> None:
    """Chat receives image bytes from the shared source ID; only valid citations link."""
    source_id = str(uuid4())
    model = RecordingFakeChatModel(
        responses=["I can see the image [[cite:S1:1]]. Invalid [[cite:S2:1]] and [[cite:S1:2]]."]
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))
    png = (Path(__file__).parent / "fixtures/tiny.png").read_bytes()
    source = client.put(
        f"/api/attachments/{source_id}",
        content=png,
        headers={"content-type": "image/png", "x-file-name": "diagram.png"},
    )
    assert source.status_code == 200

    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Explain this."},
                        {
                            "type": "file",
                            "data": source_id,
                            "mimeType": "image/png",
                            "filename": "diagram.png",
                        },
                    ],
                }
            ]
        },
    )

    assert response.status_code == 200
    stream_text = "".join(
        json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")
    )
    citation = f"[diagram.png, p. 1](/api/attachments/{source_id}?page=1#page=1)"
    assert f"I can see the image {citation}." in stream_text
    assert f"**Sources:** {citation}" in stream_text
    assert "Invalid [source unavailable] and [source unavailable]." in stream_text
    sent_content = model._seen_messages[0][-1].content
    assert any(part.get("type") == "image_url" for part in sent_content)
    assert any("[[cite:S1:1]]" in part.get("text", "") for part in sent_content)

    uploaded_source = create_source(source_id, "diagram.png", "image/png", png)
    sources = {source_id: uploaded_source}
    assert _citation_link(source_id, 1, sources, {source_id}) == (
        f"[diagram.png, p. 1](/api/attachments/{source_id}?page=1#page=1)"
    )
    assert _citation_link(source_id, 2, sources, {source_id}) == "[source unavailable]"
    assert _citation_link(source_id, 1, sources, set()) == "[source unavailable]"


def test_pdf_source_keeps_page_boundaries() -> None:
    """Extracted PDF source records retain one text slot per original page."""
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    buffer = io.BytesIO()
    writer.write(buffer)

    source = create_source(str(uuid4()), "lesson.pdf", "application/pdf", buffer.getvalue())

    assert source.page_count == 2
    assert source.pages == ("", "")


def test_chat_does_not_invent_citations_from_word_overlap() -> None:
    """Similar words do not establish that a source supports a claim."""
    source_id = str(uuid4())
    source = UploadedSource(
        id=source_id,
        filename="Carbohydrates_Review.pdf",
        media_type="application/pdf",
        data=b"%PDF-test",
        pages=(
            "Glucose provides quick energy for cellular respiration.",
            "Cellulose is a structural polysaccharide in plant cell walls.",
        ),
    )
    app = create_app(
        settings=configured_settings(),
        model=FakeListChatModel(responses=["Cellulose supports plant cell walls."]),
    )
    client = guest_client(app)
    owner = guest_owner_key(client)
    app.state.attachments.put(owner, source)

    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is cellulose used for?"},
                        {
                            "type": "file",
                            "data": source_id,
                            "mimeType": "application/pdf",
                            "filename": source.filename,
                        },
                    ],
                }
            ]
        },
    )
    stream_text = "".join(
        json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")
    )

    assert response.status_code == 200
    assert "Cellulose supports plant cell walls." in stream_text
    assert "**Sources:**" not in stream_text
    assert "/api/attachments/" not in stream_text


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": ""},
        {"role": "user", "content": "  "},
        {"role": "user"},
        {"role": "user", "content": [None]},
        {"role": "user", "content": [{"type": "text"}]},
    ],
)
def test_rejects_blank_or_malformed_user_messages(message: dict[str, object]) -> None:
    """Malformed or whitespace-only user input fails validation before reaching a model."""
    client = guest_client(
        create_app(
            settings=configured_settings(),
            model=FakeListChatModel(responses=["unused"]),
        )
    )

    response = client.post("/api/chat", json={"messages": [message]})

    assert response.status_code == 422


def test_graph_is_built_from_an_injected_langchain_model() -> None:
    """The provider-neutral graph can run against a simple in-memory LangChain model."""
    model = FakeListChatModel(responses=["A helpful answer"])
    graph = create_graph(model)

    response = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="A question")]}))

    assert response["messages"][-1].content == "A helpful answer"
    assert len(BASE_SYSTEM_PROMPT) > 0


def test_json_is_literal_context_not_a_prompt_template(monkeypatch) -> None:
    prompt = BASE_SYSTEM_PROMPT + '\nExample: {"step": "explain"}'
    monkeypatch.setattr("app.graph.BASE_SYSTEM_PROMPT", prompt)
    model = RecordingFakeChatModel(responses=["A hint"])
    graph = create_graph(model)
    asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="Help me")]}))
    assert model._seen_messages[0][0].content == prompt


def test_model_adapter_uses_only_the_current_endpoint_configuration(monkeypatch) -> None:
    """Each adapter uses its URL, model, and optional key without provider-specific options."""
    calls: list[dict[str, object]] = []

    def fake_chat_openai(**kwargs: object) -> object:
        """Capture adapter arguments instead of constructing an HTTP client."""
        calls.append(kwargs)
        return object()

    monkeypatch.setattr("app.models.ChatOpenAI", fake_chat_openai)
    create_chat_model(
        configured_settings(
            llm_base_url="https://first.example/v1",
            llm_model="model-a",
            llm_api_key="first-key",
        )
    )
    create_chat_model(
        configured_settings(
            llm_base_url="https://second.example/v1",
            llm_model="model-b",
            llm_api_key="second-key",
        )
    )

    assert calls[0]["base_url"] == "https://first.example/v1"
    assert calls[0]["model"] == "model-a"
    assert calls[0]["api_key"] == "first-key"
    assert calls[1]["base_url"] == "https://second.example/v1"
    assert calls[1]["model"] == "model-b"
    assert calls[1]["api_key"] == "second-key"
    assert calls[1]["max_retries"] == 0
    assert calls[1]["use_responses_api"] is False
    assert calls[1]["stream_usage"] is False


def test_local_model_without_key_does_not_inherit_openai_key(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-secret")
    model = create_chat_model(configured_settings(llm_api_key=""))
    assert model.openai_api_key.get_secret_value() != "unrelated-secret"
    assert model.openai_api_key.get_secret_value()


@pytest.mark.parametrize("model_name,key", [("socratic-tutor", ""), ("other", "key")])
def test_vercel_rejects_invalid_model_configuration(monkeypatch, model_name, key):
    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(ValueError):
        create_chat_model(configured_settings(llm_model=model_name, llm_api_key=key))


@pytest.mark.parametrize(
    "llm_base_url",
    ["https://openrouter.ai/api/v1", "https://openrouter.ai"],
)
def test_vercel_accepts_openrouter_model(monkeypatch, llm_base_url):
    monkeypatch.setenv("VERCEL", "1")
    create_chat_model(
        configured_settings(llm_base_url=llm_base_url, llm_model="some-model", llm_api_key="key")
    )


@pytest.mark.parametrize(
    "llm_base_url",
    [
        "https://openrouter.ai.example.com/v1",
        "https://example.com/openrouter.ai",
        "http://openrouter.ai/api/v1",
        "https://www.openrouter.ai/api/v1",
    ],
)
def test_vercel_rejects_lookalike_openrouter_url(monkeypatch, llm_base_url):
    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(ValueError):
        create_chat_model(
            configured_settings(
                llm_base_url=llm_base_url, llm_model="some-model", llm_api_key="key"
            )
        )


def test_vercel_rejects_openrouter_without_key(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(ValueError):
        create_chat_model(
            configured_settings(
                llm_base_url="https://openrouter.ai/api/v1", llm_model="some-model", llm_api_key=" "
            )
        )


def test_configured_graph_is_built_once_and_reused(monkeypatch) -> None:
    """The first configured chat builds the graph; later requests reuse it."""
    model = FakeListChatModel(responses=["First answer", "Second answer"])
    builds = 0
    original_create_graph = create_graph

    def count_graph_builds(selected_model, *args, **kwargs):
        """Count graph construction while delegating to the real graph factory."""
        nonlocal builds
        builds += 1
        return original_create_graph(selected_model, *args, **kwargs)

    monkeypatch.setattr("app.main.create_chat_model", lambda _settings: model)
    monkeypatch.setattr("app.main.create_graph", count_graph_builds)
    client = guest_client(create_app(settings=configured_settings()))

    first = client.post("/api/chat", json={"messages": [user_message("A")]})
    second = client.post("/api/chat", json={"messages": [user_message("B")]})

    assert first.status_code == second.status_code == 200
    assert builds == 1


def test_openai_compatible_stream_works_through_fastapi_and_langgraph() -> None:
    """A mocked Chat Completions SSE endpoint streams through the full Python bridge."""
    sent_requests: list[dict[str, object]] = []

    def event(delta: dict[str, str], finish_reason: str | None = None) -> str:
        """Encode one OpenAI-compatible streaming chunk as a server-sent event."""
        payload = {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    events = [
        event({"role": "assistant"}),
        event({"content": "OpenAI-compatible "}),
        event({"content": "stream works."}),
        event({}, "stop"),
        "data: [DONE]\n\n",
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        """Record the model payload and return the prepared streaming events."""
        sent_requests.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticEventStream(events),
        )

    model_http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        use_responses_api=False,
        stream_usage=False,
        streaming=True,
        http_async_client=model_http_client,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post(
        "/api/chat",
        json={
            "messages": [
                user_message("First turn"),
                {"role": "assistant", "content": [{"type": "text", "text": "Prior answer"}]},
                user_message("Second turn"),
                {"role": "assistant", "content": []},
            ]
        },
    )
    asyncio.run(model_http_client.aclose())

    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert response.status_code == 200
    assert "".join(deltas) == "OpenAI-compatible stream works."
    assert len(deltas) > 1
    sent_messages = sent_requests[0]["messages"]
    assert sent_messages[0]["role"] == "system"
    system_prompt = sent_messages[0]["content"]
    recipe = Path(__file__).resolve().parents[2] / "training/tutor_rl/prompts.py"
    training_prompt = runpy.run_path(str(recipe))["TUTOR_SYSTEM"]
    assert system_prompt.startswith("You are Tutor. Stay focused on the student's math problem.")
    assert training_prompt.format(problem="See the student's message.") in system_prompt
    assert "First turn" not in system_prompt
    assert "worked-example (invocation only):" in system_prompt
    assert "socratic-questioning (preloaded):" in system_prompt
    assert [tool["function"]["name"] for tool in sent_requests[0]["tools"]] == [
        "load_skill",
        "create_study_document",
        "present_study_element",
        "present_study_elements",
        "present_html_preview",
    ]
    assert sent_requests[0]["stop"] == ["<end_of_conversation>"]
    assert [message["content"] for message in sent_messages] == [
        BASE_SYSTEM_PROMPT,
        "First turn",
        "Prior answer",
        "Second turn",
    ]


def test_model_failure_keeps_partial_text_and_reports_a_safe_actionable_error() -> None:
    """A failed stream retains text already sent and avoids exposing endpoint details."""
    model = FakeListChatModel(responses=["partial response"], error_on_chunk_number=7)
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post("/api/chat", json={"messages": [user_message("Hi")]})

    assert response.status_code == 200
    assert '0:"p"' in response.text
    assert "model request failed" in response.text
    assert "example.invalid" not in response.text


def test_closing_a_stream_cancels_an_active_model_request() -> None:
    """Closing the HTTP stream propagates cancellation into the model's async generator."""
    model = CancellableFakeChatModel(responses=["a long response"], sleep=0.01)
    application = create_app(settings=configured_settings(), model=model)
    endpoint = next(
        route.endpoint
        for route in application.routes
        if getattr(route, "path", None) == "/api/chat"
    )

    async def receive_one_chunk_and_close() -> bytes:
        """Read one response event, then close it as if the browser pressed Stop."""
        response = await endpoint(
            ChatRequest(
                messages=[user_message("Stop this response")],
                unstable_assistantMessageId="reply",
            ),
            owner="test-owner",
        )
        stream = response.body_iterator
        first_chunk = await anext(stream)
        assert [id for id, _ in application.state.model_requests.values()] == ["reply"]
        await stream.aclose()
        assert not application.state.model_requests
        return first_chunk

    first_chunk = asyncio.run(receive_one_chunk_and_close())

    assert "0:" in first_chunk
    assert model._was_cancelled


@pytest.mark.parametrize("query", ["recent math news", ""])
def test_streamed_web_search_resumes_model_and_retains_historical_tool_parts(query, monkeypatch):
    """Exercise web search in the new graph and load old conversations containing skill traces."""
    source = {"id": "ab12cd34", "title": "Math news", "url": "https://example.invalid/math"}

    @tool(response_format="content_and_artifact")
    def web_search(query: str):
        """Search for math news."""
        if not query:
            raise ToolException("Provide a search query.")
        return ("A result for the student's question.", [source])

    monkeypatch.setattr("app.graph.make_web_search", lambda *args, **kwargs: web_search)
    requests = []

    def event(delta, finish_reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
        )

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            arguments = json.dumps({"query": query})
            events = [
                event(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "load-1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": arguments[:8]},
                            }
                        ],
                    }
                ),
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": arguments[8:]},
                            }
                        ]
                    }
                ),
                event({}, "tool_calls"),
            ]
        else:
            answer = "Read the update [[web:ab12cd34]]." if query else "Let's try a hint."
            events = [event({"content": answer}), event({}, "stop")]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticEventStream([*events, "data: [DONE]\n\n"]),
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        use_responses_api=False,
        stream_usage=False,
        streaming=True,
        http_async_client=http_client,
    )
    client = guest_client(
        create_app(settings=configured_settings(parallel_api_key="test-key"), model=model)
    )
    response = client.post("/api/chat", json={"messages": [user_message("Any recent math news?")]})

    assert len(requests) == 2
    assert requests[0]["tools"][0]["function"]["name"] == "web_search"
    assert requests[0]["stop"] == ["<end_of_conversation>"]
    messages = requests[1]["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert messages[-1]["tool_call_id"] == "load-1"
    assert ("A result" if query else "Provide a search query.") in messages[-1]["content"]
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    expected = (
        'Read the update [example.invalid](https://example.invalid/math "web-citation").'
        if query
        else ("Let's try a hint.")
    )
    assert "".join(deltas) == expected

    events = [
        (line[0], json.loads(line[2:]))
        for line in response.text.splitlines()
        if line.startswith(("b:", "c:", "a:"))
    ]
    assert [kind for kind, _ in events] == ["b", "c", "a"]
    assert all(event["toolCallId"] == "load-1" for _, event in events)
    assert events[0][1]["toolName"] == "web_search"
    assert json.loads(events[1][1]["argsTextDelta"]) == {"query": query}
    assert events[2][1].get("isError", False) == (not query)

    # The runtime serializes traces into history; keep the next turn text-only for the model.
    followup = client.post(
        "/api/chat",
        json={
            "messages": [
                user_message("Solve the equation"),
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool-call",
                            "toolCallId": "load-1",
                            "toolName": "load_skill",
                            "input": {"name": "worked-example"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool-result",
                            "toolCallId": "load-1",
                            "toolName": "load_skill",
                            "output": {"type": "json", "value": {"loaded": True}},
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "The answer is x = 4."}],
                },
                user_message("Why?"),
            ]
        },
    )
    assert followup.status_code == 200
    assert [message["role"] for message in requests[-1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    asyncio.run(http_client.aclose())


def long_history(turns: int) -> list[dict[str, object]]:
    """Alternate long user/assistant turns so the history exceeds a small budget."""
    messages: list[dict[str, object]] = []
    for i in range(turns):
        messages.append(user_message(f"Question {i} " + "x" * 200))
        answer = f"Answer {i} " + "y" * 200
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    messages.append(user_message("Latest question"))
    return messages


def test_short_chat_is_sent_unchanged() -> None:
    """Under budget, compaction makes no extra model call and changes nothing."""
    model = RecordingFakeChatModel(responses=["Reply."])
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post("/api/chat", json={"messages": [user_message("Hi")]})

    assert response.status_code == 200
    assert [m.content for m in model._seen_messages[0]] == [BASE_SYSTEM_PROMPT, "Hi"]


def test_long_chat_sends_handoff_plus_recent_turns_and_hides_summary() -> None:
    """Over budget, older turns become one handoff; recent turns stay verbatim."""
    model = RecordingFakeChatModel(responses=["SUMMARY TEXT", "Tutor reply."])
    settings = configured_settings(context_budget_tokens=200, compaction_keep_recent=3)
    client = guest_client(create_app(settings=settings, model=model))

    response = client.post("/api/chat", json={"messages": long_history(5)})

    assert response.status_code == 200
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "Tutor reply."
    assert "SUMMARY" not in response.text

    history = model._seen_messages[0]
    assert history[0].content == BASE_SYSTEM_PROMPT
    assert "SUMMARY TEXT" in history[1].content
    assert history[-1].content == "Latest question"
    # System prompt + handoff + the last three messages kept verbatim.
    assert len(history) == 5


def test_compaction_keeps_attachment_source_content_separate_from_handoff() -> None:
    """Compacted conversation history does not replace the original attached source."""
    source_text = "Distinctive source sentence: the blue enzyme binds substrate X."
    messages = [
        HumanMessage("Earlier question " + "x" * 500),
        HumanMessage(
            source_text,
            additional_kwargs={"attachment_source": True},
        ),
        HumanMessage("What did the document say about enzyme X?"),
    ]
    settings = configured_settings(context_budget_tokens=100, compaction_keep_recent=1)

    compacted = asyncio.run(
        compact_messages(FakeListChatModel(responses=["Older chat summary"]), messages, settings)
    )

    source_messages = [
        message
        for message in compacted
        if message.additional_kwargs.get("attachment_source") is True
    ]
    assert len(source_messages) == 1
    assert source_messages[0].content == source_text
    assert any("Older chat summary" in str(message.content) for message in compacted)


def test_suggested_prompts_follow_reply_as_ui_only_tool_call() -> None:
    """After the reply, up to three follow-ups are sent as a tool call, not as reply text."""
    model = FakeListChatModel(
        responses=["What rule applies here?", '["Give me a hint", "Check my answer"]']
    )
    settings = configured_settings(suggested_prompts_enabled=True)
    client = guest_client(create_app(settings=settings, model=model))

    response = client.post("/api/chat", json={"messages": [user_message("d/dx of x^2 sin x?")]})

    assert response.status_code == 200
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "What rule applies here?"
    assert "suggest_next_prompts" in response.text
    assert "Give me a hint" in response.text and "Check my answer" in response.text


def test_suggestion_tool_parts_are_dropped_from_history() -> None:
    """Follow-up prompt parts from earlier replies are not sent back to the model."""
    messages = _messages_for_graph(
        [
            user_message("Question"),
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Earlier reply"},
                    {
                        "type": "tool-call",
                        "toolCallId": "suggest-1",
                        "toolName": "suggest_next_prompts",
                        "args": {"prompts": ["Give me a hint"]},
                        "result": {"shown": True},
                    },
                ],
            },
            user_message("Give me a hint"),
        ]
    )

    assert [message.content for message in messages] == [
        "Question",
        "Earlier reply",
        "Give me a hint",
    ]


def test_study_element_tool_is_streamed_to_the_native_ui() -> None:
    """The graph executes a validated study tool and emits assistant-stream tool events."""
    requests = []
    args = {
        "kind": "mcq",
        "question": "Where does photosynthesis occur?",
        "correct_option_ids": ["a"],
        "options": [
            {"id": "a", "label": "Chloroplast"},
            {"id": "b", "label": "Mitochondrion"},
        ],
    }

    def event(delta, finish_reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
        )

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            events = [
                event(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "study-1",
                                "type": "function",
                                "function": {
                                    "name": "present_study_element",
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    }
                ),
                event({}, "tool_calls"),
            ]
        else:
            events = [event({"content": "Choose an answer."}), event({}, "stop")]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticEventStream([*events, "data: [DONE]\n\n"]),
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        use_responses_api=False,
        stream_usage=False,
        streaming=True,
        http_async_client=http_client,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post(
        "/api/chat",
        json={"messages": [user_message("Quiz me on photosynthesis.")]},
    )
    asyncio.run(http_client.aclose())

    assert response.status_code == 200
    tool_names = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert {
        "load_skill",
        "present_study_element",
        "present_study_elements",
        "present_html_preview",
    } <= tool_names
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert json.loads(requests[1]["messages"][-1]["content"]) == {"presented": True}

    events = [
        (line[0], json.loads(line[2:]))
        for line in response.text.splitlines()
        if line.startswith(("b:", "c:", "a:"))
    ]
    assert [kind for kind, _ in events] == ["b", "c", "a"]
    assert events[0][1]["toolName"] == "present_study_element"
    assert json.loads(events[1][1]["argsTextDelta"]) == args
    assert events[2][1]["result"] == {"presented": True}


@pytest.mark.parametrize(
    "finish,has_error", [("stop", False), ("length", True), (None, True), ("content_filter", True)]
)
def test_stream_terminal_state(finish, has_error):
    def event(delta, reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
            )
            + "\n\n"
        )

    events = [event({"role": "assistant"}), event({"content": "Partial answer."})]
    if finish is not None:
        events += [event({}, finish), "data: [DONE]\n\n"]
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=StaticEventStream(events)
        )

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="fixture",
        streaming=True,
        http_async_client=transport,
        max_retries=0,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post("/api/chat", json={"messages": [user_message("Explain")]})
    asyncio.run(transport.aclose())
    assert "Partial answer." in response.text
    assert any(line.startswith("3:") for line in response.text.splitlines()) is has_error
    assert len(requests) == 1


@pytest.mark.parametrize(
    "first,second,has_error",
    [
        ("stop", "stop", False),
        ("tool_calls", "tool_calls", False),
        ("function_call", "function_call", False),
        ("length", "length", True),
        ("content_filter", "content_filter", True),
        ("error", "error", True),
        ("stop", "length", True),
        ("length", "stop", True),
        (None, None, True),
    ],
)
def test_duplicated_finish_reasons(first, second, has_error):
    def event(delta, reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
            )
            + "\n\n"
        )

    events = [
        event({"role": "assistant"}),
        event({"content": "Partial answer."}),
        event({}, first),
        event({}, second),
        "data: [DONE]\n\n",
    ]
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=StaticEventStream(events)
        )

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="fixture",
        streaming=True,
        http_async_client=transport,
        max_retries=0,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post("/api/chat", json={"messages": [user_message("Explain")]})
    asyncio.run(transport.aclose())
    assert "Partial answer." in response.text
    assert any(line.startswith("3:") for line in response.text.splitlines()) is has_error
    assert len(requests) == 1


def test_duplicated_tool_calls_finish_reason_still_executes_tool() -> None:
    requests = []
    args = {
        "kind": "mcq",
        "question": "Where does photosynthesis occur?",
        "correct_option_ids": ["a"],
        "options": [
            {"id": "a", "label": "Chloroplast"},
            {"id": "b", "label": "Mitochondrion"},
        ],
    }

    def event(delta, finish_reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
        )

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            events = [
                event(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "study-1",
                                "type": "function",
                                "function": {
                                    "name": "present_study_element",
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    }
                ),
                event({}, "tool_calls"),
                event({}, "tool_calls"),
            ]
        else:
            events = [event({"content": "Choose an answer."}), event({}, "stop")]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticEventStream([*events, "data: [DONE]\n\n"]),
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        use_responses_api=False,
        stream_usage=False,
        streaming=True,
        http_async_client=http_client,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))

    response = client.post(
        "/api/chat",
        json={"messages": [user_message("Quiz me on photosynthesis.")]},
    )
    asyncio.run(http_client.aclose())

    assert response.status_code == 200
    assert len(requests) == 2
    assert requests[1]["messages"][-1]["role"] == "tool"
    events = [
        (line[0], json.loads(line[2:]))
        for line in response.text.splitlines()
        if line.startswith(("b:", "c:", "a:"))
    ]
    assert [kind for kind, _ in events] == ["b", "c", "a"]
    assert events[0][1]["toolName"] == "present_study_element"
    assert json.loads(events[1][1]["argsTextDelta"]) == args
    assert events[2][1]["result"] == {"presented": True}


def test_rejected_finish_reason_is_logged(caplog):
    def event(delta, reason=None):
        return (
            "data: "
            + json.dumps(
                {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
            )
            + "\n\n"
        )

    events = [
        event({"role": "assistant"}),
        event({"content": "Partial answer."}),
        event({}, "length"),
        "data: [DONE]\n\n",
    ]

    def respond(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=StaticEventStream(events)
        )

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="fixture",
        streaming=True,
        http_async_client=transport,
        max_retries=0,
    )
    client = guest_client(create_app(settings=configured_settings(), model=model))
    with caplog.at_level(logging.WARNING, logger="app.graph"):
        response = client.post("/api/chat", json={"messages": [user_message("Explain")]})
    asyncio.run(transport.aclose())
    assert any(line.startswith("3:") for line in response.text.splitlines())
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.graph" and record.levelno >= logging.WARNING
    ]
    assert any("length" in message and "test-model" in message for message in warnings)
    assert all("Partial answer." not in message for message in warnings)


@pytest.mark.parametrize("after_delta", [False, True])
def test_sse_stall_times_out(after_delta):
    class StalledStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if after_delta:
                payload = {
                    "id": "test",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [
                        {"index": 0, "delta": {"content": "Partial answer."}, "finish_reason": None}
                    ],
                }
                yield ("data: " + json.dumps(payload) + "\n\n").encode()
            await asyncio.Event().wait()

    def respond(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=StalledStream()
        )

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="fixture",
        streaming=True,
        http_async_client=transport,
        max_retries=0,
    )
    settings = configured_settings(
        chat_max_runtime_s=10 if after_delta else 0.5, chat_idle_timeout_s=0.1
    )
    response = guest_client(create_app(settings=settings, model=model)).post(
        "/api/chat", json={"messages": [user_message("Explain")]}
    )
    asyncio.run(transport.aclose())
    assert "too long" in response.text
    if after_delta:
        assert "Partial answer." in response.text


def test_preparation_timeout_reports_error_and_releases_admission(monkeypatch):
    async def stalled(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("app.main.compact_messages", stalled)
    app = create_app(
        settings=configured_settings(chat_max_runtime_s=0.05),
        model=FakeListChatModel(responses=["unused"]),
    )
    client = guest_client(app)
    response = client.post("/api/chat", json={"messages": [user_message("Explain")]})
    assert "too long" in response.text
    assert not app.state.model_requests
    assert client.post("/api/chat", json={"messages": [user_message("Again")]}).status_code == 200


@pytest.mark.parametrize(
    "bad_event", ["data: {bad}\n\n", 'data: {"error":{"message":"private detail"}}\n\n']
)
def test_malformed_or_error_sse_reports_safe_error(bad_event):
    def respond(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticEventStream([bad_event]),
        )

    transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key="fixture",
        streaming=True,
        http_async_client=transport,
        max_retries=0,
    )
    response = guest_client(create_app(settings=configured_settings(), model=model)).post(
        "/api/chat", json={"messages": [user_message("Explain")]}
    )
    asyncio.run(transport.aclose())
    assert any(line.startswith("3:") for line in response.text.splitlines())
    assert "private detail" not in response.text


def test_cold_start_can_exceed_idle_deadline(monkeypatch):
    async def delayed_compaction(*args):
        await asyncio.sleep(0.06)
        return args[1]

    class SlowModel(FakeListChatModel):
        async def _astream(self, messages, **kwargs):
            await asyncio.sleep(0.06)
            async for chunk in super()._astream(messages, **kwargs):
                yield chunk

    monkeypatch.setattr("app.main.compact_messages", delayed_compaction)
    app = create_app(
        settings=configured_settings(chat_max_runtime_s=1, chat_idle_timeout_s=0.02),
        model=SlowModel(responses=["Ready"]),
    )
    response = guest_client(app).post("/api/chat", json={"messages": [user_message("Hi")]})
    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "Ready"
    assert "too long" not in response.text


def test_idle_deadline_begins_with_provider_event():
    from langchain_core.messages import AIMessageChunk

    async def consume():
        release_provider = asyncio.Event()
        received = []
        update_received = asyncio.Event()

        async def events():
            yield "updates", {}
            await release_provider.wait()
            yield "messages", (AIMessageChunk(content="first"), {})
            await asyncio.Event().wait()

        async def collect():
            async for event in _deadline_events(events(), 0.02):
                received.append(event)
                if event[0] == "updates":
                    update_received.set()

        task = asyncio.create_task(collect())
        try:
            await asyncio.wait_for(update_received.wait(), timeout=2)
            done, _ = await asyncio.wait({task}, timeout=0.1)
            assert not done, "idle deadline started before the provider event"
            release_provider.set()
            done, _ = await asyncio.wait({task}, timeout=2)
            assert done, "idle watchdog did not activate"
            with pytest.raises(TimeoutError):
                await task
            assert [event[0] for event in received] == ["updates", "messages"]
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(consume())


def test_no_suggestions_when_model_returns_none_or_garbage() -> None:
    """An empty list or unparsable output adds nothing to the stream."""
    for output in ["[]", "Sure! Here are some ideas."]:
        model = FakeListChatModel(responses=["Hi there!", output])
        settings = configured_settings(suggested_prompts_enabled=True)
        client = guest_client(create_app(settings=settings, model=model))

        response = client.post("/api/chat", json={"messages": [user_message("Hello")]})

        assert response.status_code == 200
        assert "suggest_next_prompts" not in response.text


def test_suggestion_parser_caps_count_and_length() -> None:
    """At most three distinct, short prompts are kept."""
    from app.suggestions import _parse

    long = "x" * 200
    assert _parse('["a", "b", "a", "c", "d"]') == ["a", "b", "c"]
    assert _parse(f'["ok", "{long}", 5]') == ["ok"]
    assert _parse("no list here") == []


def test_suggestions_are_enabled_by_default() -> None:
    settings = Settings(
        _env_file=None, llm_base_url="https://example.invalid/v1", llm_model="test-model"
    )
    model = FakeListChatModel(responses=["Try a rule.", '["Give me a hint"]'])
    response = guest_client(create_app(settings=settings, model=model)).post(
        "/api/chat", json={"messages": [user_message("Help me start")]}
    )
    assert "suggest_next_prompts" in response.text
    assert "Give me a hint" in response.text


def test_search_prompt_and_skill_allow_automatic_search() -> None:
    from app.graph import SKILLS, WEB_SEARCH_PROMPT

    assert "web-search" in SKILLS
    assert "call web_search before answering" in WEB_SEARCH_PROMPT
    assert "Search only once" in WEB_SEARCH_PROMPT
    assert "second or third" in WEB_SEARCH_PROMPT


def test_expired_historical_attachment_does_not_block_new_text():
    model = RecordingFakeChatModel(responses=["ok"])
    client = guest_client(create_app(settings=configured_settings(), model=model))
    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "old"},
                        {"type": "file", "data": str(uuid4())},
                    ],
                },
                {"role": "assistant", "content": "old answer"},
                {"role": "user", "content": "new question"},
            ]
        },
    )
    assert response.status_code == 200


def test_compaction_handoff_survives_tool_loop_and_retry() -> None:
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from openai import APIError

    class ToolRetryModel(FakeListChatModel):
        _summaries: list = PrivateAttr(default_factory=list)
        _calls: list = PrivateAttr(default_factory=list)

        async def ainvoke(self, messages, config=None, **kwargs):
            self._summaries.append(messages)
            return AIMessage("Goal: understand the early goal")

        async def _astream(self, messages, **kwargs):
            self._calls.append(list(messages))
            if len(self._calls) == 1:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_calls=[
                            {
                                "name": "load_skill",
                                "args": {"name": "missing"},
                                "id": "call-1",
                                "type": "tool_call",
                            }
                        ],
                    )
                )
            elif len(self._calls) == 2:
                raise APIError(
                    "tool call validation failed",
                    request=httpx.Request("POST", "https://model.invalid"),
                    body={"code": "tool_use_failed"},
                )
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content="A useful reply"))

    model = ToolRetryModel(responses=["unused"])
    client = guest_client(
        create_app(
            settings=configured_settings(context_budget_tokens=200, compaction_keep_recent=3),
            model=model,
        )
    )
    history = long_history(8)
    history[0] = user_message("My early goal is to understand eigenvectors " + "x" * 200)
    response = client.post("/api/chat", json={"messages": history})

    assert len(model._summaries) == 1
    assert "My early goal is to understand eigenvectors" in model._summaries[0][1].text
    assert len(model._calls) == 3
    assert all(
        any("Goal: understand the early goal" in m.text for m in call) for call in model._calls
    )
    assert all(any(m.text == "Latest question" for m in call) for call in model._calls)
    assert "Goal: understand the early goal" not in response.text
    assert "A useful reply" in response.text
