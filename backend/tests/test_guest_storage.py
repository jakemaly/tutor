from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_guest_can_reload_history_but_another_browser_cannot_read_it():
    app = create_app(Settings(_env_file=None))
    guest = TestClient(app)
    created = guest.post("/api/threads", json={"id": "draft-1"})
    assert created.status_code == 201
    thread = created.json()["remoteId"]
    assert guest.post("/api/threads", json={"id": "draft-1"}).json()["remoteId"] == thread
    item = {"parentId": None, "message": {"id": "m1", "role": "user", "content": []}}
    assert (
        guest.patch(
            f"/api/threads/{thread}/history", json={"operation": "append", "item": item}
        ).status_code
        == 204
    )
    reopened = TestClient(app, cookies=guest.cookies)
    assert reopened.get(f"/api/threads/{thread}/history").json() == {
        "messages": [item],
        "headId": "m1",
    }
    stranger = TestClient(app)
    assert stranger.get("/api/threads").json() == {"threads": []}
    assert stranger.get(f"/api/threads/{thread}/history").status_code == 404
    assert stranger.delete(f"/api/threads/{thread}").status_code == 404


def test_private_attachment_only_opens_for_uploading_browser():
    app = create_app(Settings(_env_file=None))
    guest = TestClient(app)
    path = f"/api/attachments/{uuid4()}"
    assert (
        guest.put(
            path,
            content=(Path(__file__).parent / "fixtures/tiny.png").read_bytes(),
            headers={"content-type": "image/png", "x-file-name": "diagram.png"},
        ).status_code
        == 200
    )
    assert guest.get(path).content == (Path(__file__).parent / "fixtures/tiny.png").read_bytes()
    stranger = TestClient(app)
    assert stranger.get(path).status_code == 404
    assert stranger.delete(path).status_code == 204
    assert guest.get(path).status_code == 200


def test_late_parent_does_not_move_the_saved_head_back():
    guest = TestClient(create_app(Settings(_env_file=None)))
    thread = guest.post("/api/threads", json={"id": "draft-late-parent"}).json()["remoteId"]
    history = f"/api/threads/{thread}/history"
    for message_id, parent_id in [("answer", "question"), ("question", None)]:
        item = {"parentId": parent_id, "message": {"id": message_id, "content": []}}
        assert guest.patch(history, json={"operation": "append", "item": item}).status_code == 204

    assert guest.get(history).json()["headId"] == "answer"


def test_deleting_thread_preserves_attachment_for_concurrent_history_edits():
    guest = TestClient(create_app(Settings(_env_file=None)))
    source_id = str(uuid4())
    path = f"/api/attachments/{source_id}"
    assert (
        guest.put(
            path,
            content=(Path(__file__).parent / "fixtures/tiny.png").read_bytes(),
            headers={"content-type": "image/png", "x-file-name": "diagram.png"},
        ).status_code
        == 200
    )
    thread = guest.post("/api/threads", json={"id": "draft-delete"}).json()["remoteId"]
    item = {
        "parentId": None,
        "message": {"id": "m1", "role": "user", "attachments": [{"id": source_id}]},
    }
    assert (
        guest.patch(
            f"/api/threads/{thread}/history", json={"operation": "append", "item": item}
        ).status_code
        == 204
    )
    assert guest.delete(f"/api/threads/{thread}").status_code == 204
    assert guest.get(path).status_code == 200


def test_deleting_one_of_two_threads_preserves_shared_attachment():
    guest = TestClient(create_app(Settings(_env_file=None)))
    source_id = str(uuid4())
    path = f"/api/attachments/{source_id}"
    assert (
        guest.put(
            path,
            content=(Path(__file__).parent / "fixtures/tiny.png").read_bytes(),
            headers={"content-type": "image/png", "x-file-name": "diagram.png"},
        ).status_code
        == 200
    )
    threads = [
        guest.post("/api/threads", json={"id": str(index)}).json()["remoteId"] for index in range(2)
    ]
    for thread in threads:
        item = {
            "parentId": None,
            "message": {"id": "m1", "role": "user", "attachments": [{"id": source_id}]},
        }
        assert (
            guest.patch(
                f"/api/threads/{thread}/history", json={"operation": "append", "item": item}
            ).status_code
            == 204
        )
    assert guest.delete(f"/api/threads/{threads[0]}").status_code == 204
    assert guest.get(path).status_code == 200
    assert guest.delete(f"/api/threads/{threads[1]}").status_code == 204
    assert guest.get(path).status_code == 200
