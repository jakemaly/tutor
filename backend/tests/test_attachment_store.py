from concurrent.futures import ThreadPoolExecutor

import pytest

from app.attachment_store import AttachmentStorageFull, InMemoryAttachmentStore
from app.documents import UploadedSource


def source(source_id: str, data: bytes = b"1234") -> UploadedSource:
    return UploadedSource(source_id, "test.png", "image/png", data, ("",))


def test_store_removes_expired_files(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("app.attachment_store.time.monotonic", lambda: clock[0])
    first = InMemoryAttachmentStore(max_bytes=4, ttl_seconds=10)
    second = first
    first.put(source("one"))
    assert second.get("one") == source("one")
    with pytest.raises(AttachmentStorageFull):
        second.put(source("two"))
    clock[0] += 11
    second.put(source("two"))
    assert first.get("one") is None
    assert first.get("two") == source("two")
    first.delete("two")
    assert second.get("two") is None


def test_capacity_is_enforced_for_concurrent_writes():
    store = InMemoryAttachmentStore(max_bytes=4)

    def write(index):
        try:
            store.put(source(str(index)))
            return True
        except AttachmentStorageFull:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(write, range(2))) == [False, True]
