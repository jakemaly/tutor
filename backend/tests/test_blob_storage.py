from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

from azure.core.exceptions import ResourceNotFoundError
from PIL import Image
from pypdf import PdfWriter

from app import documents
from app.artifacts import DEFAULT_TTL_SECONDS, BlobArtifacts
from app.attachment_store import BlobAttachments


class FakeContainer:
    def __init__(self):
        self.blobs = {}

    def upload_blob(self, name, data, *, metadata, content_settings, overwrite=False):
        self.blobs[name] = SimpleNamespace(
            properties=SimpleNamespace(metadata=metadata, content_settings=content_settings),
            readall=lambda: data,
        )

    def download_blob(self, name):
        if name not in self.blobs:
            raise ResourceNotFoundError()
        return self.blobs[name]

    def delete_blob(self, name):
        if self.blobs.pop(name, None) is None:
            raise ResourceNotFoundError()


def test_shared_artifacts_are_owner_scoped_and_expire():
    container, clock = FakeContainer(), [1000.0]
    first, second = (BlobArtifacts(container, clock=lambda: clock[0]) for _ in range(2))
    item = first.put("owner", "notes.pdf", "application/pdf", b"pdf")
    assert second.get("owner", item.id) == item
    assert second.get("other", item.id) is None
    assert second.get("owner", "missing") is None
    clock[0] += DEFAULT_TTL_SECONDS
    assert second.get("owner", item.id) is None


def test_blob_attachments_are_owner_scoped_and_parse_each_pdf_once():
    output = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(output)
    source_id = str(uuid4())
    documents._pdf_pages.cache_clear()
    source = documents.create_source(source_id, "a b.pdf", "application/pdf", output.getvalue())
    store = BlobAttachments(FakeContainer())
    store.put("owner", source)
    assert store.get("owner", source_id) == store.get("owner", source_id) == source
    assert documents._pdf_pages.cache_info().misses == 1
    assert store.get("other", source_id) is None
    store.delete("owner", source_id)
    store.delete("owner", source_id)
    assert store.get("owner", source_id) is None


def test_images_saved_under_older_limits_still_open():
    output = BytesIO()
    Image.new("RGB", (5000, 5000)).save(output, format="PNG")
    source_id = str(uuid4())
    source = documents.UploadedSource(source_id, "old.png", "image/png", output.getvalue(), ("",))
    store = BlobAttachments(FakeContainer())
    store.put("owner", source)
    assert store.get("owner", source_id) == source
