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


class FakeContainer:
    def __init__(self):
        self.blobs = {}

    def upload_blob(self, name, data, **kwargs):
        self.blobs[name] = (data, kwargs["metadata"], kwargs["content_settings"].content_type)

    def download_blob(self, name):
        from types import SimpleNamespace

        from azure.core.exceptions import ResourceNotFoundError

        if name not in self.blobs:
            raise ResourceNotFoundError()
        data, metadata, media_type = self.blobs[name]
        return SimpleNamespace(
            properties=SimpleNamespace(
                metadata=metadata,
                content_settings=SimpleNamespace(content_type=media_type),
                size=len(data),
            ),
            readall=lambda: data,
        )

    def delete_blob(self, name):
        from azure.core.exceptions import ResourceNotFoundError

        if name not in self.blobs:
            raise ResourceNotFoundError()
        del self.blobs[name]


@pytest.fixture
def blob_store(monkeypatch):
    from types import SimpleNamespace

    from app.attachment_store import BlobAttachments

    container = FakeContainer()
    monkeypatch.setattr("app.attachment_store.ContainerClient", lambda **kwargs: container)
    settings = SimpleNamespace(
        azure_storage_account_url="https://example.com",
        azure_storage_container="test",
        azure_storage_sas=SimpleNamespace(get_secret_value=lambda: "token"),
    )
    return BlobAttachments(settings)


def test_blob_cache_reuses_pages_and_isolates_owners(blob_store, monkeypatch):
    calls = []

    def parse(source_id, filename, media_type, data):
        calls.append(data)
        return UploadedSource(source_id, filename, media_type, data, (data.decode(),))

    monkeypatch.setattr("app.attachment_store.create_source", parse)
    original = UploadedSource("source", "notes.pdf", "application/pdf", b"first", ("first",))
    blob_store.put("one", original)
    blob_store.put("two", original)
    assert blob_store.container.blobs["one/source"][0] == b"first"
    assert blob_store.get("one", "source").pages == ("first",)
    assert blob_store.get("one", "source").pages == ("first",)
    assert blob_store.get("two", "source").pages == ("first",)
    assert calls == [b"first", b"first"]
    blob_store.container.blobs["one/source"] = (
        b"changed",
        {"filename": "notes.pdf"},
        "application/pdf",
    )
    assert blob_store.get("one", "source").pages == ("changed",)
    assert calls[-1] == b"changed"


def test_blob_cache_invalidates_overwrites_and_deletes(blob_store, monkeypatch):
    calls = []

    def parse(source_id, filename, media_type, data):
        calls.append(data)
        return UploadedSource(source_id, filename, media_type, data, (str(len(calls)),))

    monkeypatch.setattr("app.attachment_store.create_source", parse)
    original = UploadedSource("source", "notes.pdf", "application/pdf", b"pdf", ("page",))
    blob_store.put("owner", original)
    assert blob_store.get("owner", "source").pages == ("1",)
    blob_store.put("owner", original)
    assert blob_store.get("owner", "source").pages == ("2",)
    blob_store.delete("owner", "source")
    assert blob_store.get("owner", "source") is None
    blob_store.put("owner", original)
    assert blob_store.get("owner", "source").pages == ("3",)


def test_blob_cache_is_bounded(blob_store, monkeypatch):
    import app.attachment_store as attachment_store

    monkeypatch.setattr(attachment_store, "MAX_CACHED_PDFS", 2, raising=False)
    calls = []

    def parse(source_id, filename, media_type, data):
        calls.append(source_id)
        return UploadedSource(source_id, filename, media_type, data, ("page",))

    monkeypatch.setattr(attachment_store, "create_source", parse)
    for source_id in ("one", "two", "three"):
        blob_store.put(
            "owner", UploadedSource(source_id, "notes.pdf", "application/pdf", b"pdf", ())
        )
        blob_store.get("owner", source_id)
    blob_store.get("owner", "one")
    assert calls == ["one", "two", "three", "one"]


def test_blob_cache_with_real_pdf(blob_store, monkeypatch):
    from io import BytesIO
    from uuid import uuid4

    from pypdf import PdfWriter

    import app.attachment_store as attachment_store

    output = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(output)
    source_id = str(uuid4())
    original = attachment_store.create_source(
        source_id, "notes.pdf", "application/pdf", output.getvalue()
    )
    blob_store.put("owner", original)
    create = attachment_store.create_source
    calls = []

    def parse(*args):
        calls.append(args)
        return create(*args)

    monkeypatch.setattr(attachment_store, "create_source", parse)
    assert blob_store.get("owner", source_id) == original
    assert blob_store.get("owner", source_id) == original
    assert len(calls) == 1


def test_blob_rejects_oversized_raw_data_before_read(blob_store, monkeypatch):
    from types import SimpleNamespace

    from app.documents import MAX_ATTACHMENT_BYTES

    download = SimpleNamespace(
        properties=SimpleNamespace(
            metadata={"filename": "notes.pdf"},
            content_settings=SimpleNamespace(content_type="application/pdf"),
            size=MAX_ATTACHMENT_BYTES + 1,
        ),
        readall=lambda: pytest.fail("oversized blob downloaded"),
    )
    monkeypatch.setattr(blob_store.container, "download_blob", lambda name: download)
    with pytest.raises(ValueError, match="too large"):
        blob_store.get("owner", "source")
