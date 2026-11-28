from threading import Lock
from urllib.parse import quote, unquote

from azure.core.credentials import AzureSasCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import ContainerClient, ContentSettings
from fastapi import HTTPException

from app.config import Settings
from app.documents import UploadedSource, create_source

MAX_ATTACHMENT_STORAGE_BYTES = 100 * 1024 * 1024


class MemoryAttachments:
    def __init__(self):
        self.items: dict[tuple[str, str], UploadedSource] = {}
        self.lock = Lock()

    def put(self, owner: str, source: UploadedSource) -> None:
        key = owner, source.id
        with self.lock:
            previous = self.items.get(key)
            size = sum(len(item.data) for item in self.items.values())
            if size - (len(previous.data) if previous else 0) + len(source.data) > (
                MAX_ATTACHMENT_STORAGE_BYTES
            ):
                raise HTTPException(413, "Attachment storage is full. Remove a file and try again.")
            self.items[key] = source

    def get(self, owner: str, source_id: str) -> UploadedSource | None:
        with self.lock:
            return self.items.get((owner, source_id))

    def delete(self, owner: str, source_id: str) -> None:
        with self.lock:
            self.items.pop((owner, source_id), None)


class BlobAttachments:
    def __init__(self, settings: Settings):
        self.container = ContainerClient(
            account_url=settings.azure_storage_account_url,
            container_name=settings.azure_storage_container,
            credential=AzureSasCredential(settings.azure_storage_sas.get_secret_value()),
            retry_total=1,
            connection_timeout=5,
            read_timeout=15,
        )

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
        return create_source(
            source_id,
            unquote(download.properties.metadata["filename"]),
            download.properties.content_settings.content_type,
            download.readall(),
        )

    def delete(self, owner: str, source_id: str) -> None:
        try:
            self.container.delete_blob(f"{owner}/{source_id}")
        except ResourceNotFoundError:
            pass
