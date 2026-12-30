import pytest
from release_verify import ADAPTER_PATH, first_content, validate_models


def test_release_model_list_must_expose_only_trained_alias():
    validate_models({"data": [{"id": "socratic-tutor", "root": ADAPTER_PATH}]})
    for data in (
        [],
        [{"id": "socratic-tutor-base"}],
        [{"id": "socratic-tutor", "root": "/wrong"}],
        [{"id": "socratic-tutor", "root": ADAPTER_PATH}, {"id": "socratic-tutor-base"}],
    ):
        with pytest.raises(ValueError):
            validate_models({"data": data})


def test_first_content_ignores_role_and_reasoning_and_rejects_unfinished_stream():
    lines = [
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
        b'data: {"choices":[{"delta":{"reasoning":"hidden"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
    ]
    assert first_content(lines) == "Hello"
    with pytest.raises(ValueError):
        first_content([b"data: [DONE]\n"])
