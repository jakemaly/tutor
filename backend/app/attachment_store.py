import time
from threading import Lock
from typing import Protocol
from urllib.parse import quote, unquote

from azure.core.credentials import AzureSasCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import ContainerClient, ContentSettings
from fastapi import HTTPException

from app.config import Settings
from app.documents import UploadedSource, create_source

MAX_ATTACHMENT_STORAGE_BYTES = 100 * 1024 * 1024


class AttachmentStore(Protocol):
    """Storage operations are scoped to the guest who owns the attachment."""

    def put(self, owner: str, source: UploadedSource) -> None: ...
    def get(self, owner: str, source_id: str) -> UploadedSource | None: ...
    def delete(self, owner: str, source_id: str) -> None: ...


class UnavailableAttachments:
    """Make a missing hosted storage configuration fail before a file can be lost."""

    @staticmethod
    def _unavailable() -> HTTPException:
        return HTTPException(503, "Attachment storage is not configured for this deployment.")

    def put(self, owner: str, source: UploadedSource) -> None:
        raise self._unavailable()

    def get(self, owner: str, source_id: str) -> UploadedSource | None:
        raise self._unavailable()

    def delete(self, owner: str, source_id: str) -> None:
        raise self._unavailable()


class MemoryAttachments:
    """Bounded local storage with expiry after the last access."""

    def __init__(
        self, *, max_bytes: int = MAX_ATTACHMENT_STORAGE_BYTES, ttl_seconds: int = 24 * 60 * 60
    ):
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_seconds
        self.items: dict[tuple[str, str], tuple[UploadedSource, float]] = {}
        self.lock = Lock()

    def _expire(self, now: float) -> None:
        self.items = {key: entry for key, entry in self.items.items() if entry[1] > now}

    def put(self, owner: str, source: UploadedSource) -> None:
        key = owner, source.id
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            used = sum(
                len(item.data) for stored_key, (item, _) in self.items.items() if stored_key != key
            )
            if used + len(source.data) > self.max_bytes:
                raise HTTPException(413, "Attachment storage is full. Remove a file and try again.")
            self.items[key] = (source, now + self.ttl_seconds)

    def get(self, owner: str, source_id: str) -> UploadedSource | None:
        key = owner, source_id
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            existing = self.items.get(key)
            if existing is None:
                return None
            source, _ = existing
            self.items[key] = (source, now + self.ttl_seconds)
            return source

    def delete(self, owner: str, source_id: str) -> None:
        with self.lock:
            self.items.pop((owner, source_id), None)


def blob_container(settings: Settings) -> ContainerClient | None:
    if not (
        settings.azure_storage_account_url
        and settings.azure_storage_container
        and settings.azure_storage_sas
    ):
        return None
    return ContainerClient(
        account_url=settings.azure_storage_account_url,
        container_name=settings.azure_storage_container,
        credential=AzureSasCredential(settings.azure_storage_sas.get_secret_value()),
        retry_total=1,
        connection_timeout=5,
        read_timeout=15,
    )


class BlobAttachments:
    def __init__(self, container: ContainerClient):
        self.container = container

    def put(self, owner: str, source: UploadedSource) -> None:
        self.container.upload_blob(
            f"{owner}/{source.id}",
            source.data,
            overwrite=True,
            metadata={"filename": quote(source.filename, safe="")},
            content_settings=ContentSettings(content_type=source.media_type),
        )

    def get(self, owner: str, source_id: str) -> UploadedSource | None:
        try:
            download = self.container.download_blob(f"{owner}/{source_id}")
        except ResourceNotFoundError:
            return None
        filename = unquote(download.properties.metadata["filename"])
        media_type = download.properties.content_settings.content_type
        data = download.readall()
        if media_type == "application/pdf":
            return create_source(source_id, filename, media_type, data)
        # Images were checked on upload. Rechecking would break chats saved under older limits.
        return UploadedSource(source_id, filename, media_type, data, ("",))

    def delete(self, owner: str, source_id: str) -> None:
        try:
            self.container.delete_blob(f"{owner}/{source_id}")
        except ResourceNotFoundError:
            pass
