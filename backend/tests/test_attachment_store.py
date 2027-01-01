from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from app.attachment_store import MemoryAttachments
from app.documents import UploadedSource


def source(source_id: str, data: bytes = b"1234") -> UploadedSource:
    return UploadedSource(source_id, "test.png", "image/png", data, ("",))


def test_store_removes_expired_files(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("app.attachment_store.time.monotonic", lambda: clock[0])
    first = MemoryAttachments(max_bytes=4, ttl_seconds=10)
    second = first
    first.put("guest", source("one"))
    assert second.get("guest", "one") == source("one")
    with pytest.raises(HTTPException) as error:
        second.put("guest", source("two"))
    assert error.value.status_code == 413
    clock[0] += 11
    second.put("guest", source("two"))
    assert first.get("guest", "one") is None
    assert first.get("guest", "two") == source("two")
    first.delete("guest", "two")
    assert second.get("guest", "two") is None


def test_capacity_is_enforced_for_concurrent_writes():
    store = MemoryAttachments(max_bytes=4)

    def write(index):
        try:
            store.put(str(index), source(str(index)))
            return True
        except HTTPException as error:
            assert error.status_code == 413
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(write, range(2))) == [False, True]
