"""Short-lived in-memory store for generated files, so bytes never pass through the model."""

import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import quote, unquote

from azure.core.credentials import AzureSasCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import ContainerClient, ContentSettings

from app.config import Settings

DEFAULT_TTL_SECONDS = 30 * 60
DEFAULT_MAX_ITEMS = 50
DEFAULT_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Artifact:
    id: str
    filename: str
    media_type: str
    data: bytes
    expires_at: float


class ArtifactBackend(Protocol):
    """What the tool and the download route need from a store.

    ArtifactStore below keeps files in this process's memory. A deployment that spans several
    processes or serverless instances should pass an implementation backed by shared storage
    (for example object storage with signed URLs) to create_app(artifacts=...).
    """

    def put(self, filename: str, media_type: str, data: bytes) -> Artifact: ...

    def get(self, artifact_id: str) -> Artifact | None: ...


class ArtifactStore:
    """Capability-URL storage: an unguessable id is the only key, and entries expire quickly.

    State is per process. A multi-instance or serverless deployment needs a shared store
    (for example object storage with signed URLs) behind this same put/get interface.
    """

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_items: int = DEFAULT_MAX_ITEMS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._ttl, self._max_items, self._max_bytes, self._clock = (
            ttl_seconds,
            max_items,
            max_bytes,
            clock,
        )
        self._items: OrderedDict[str, Artifact] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, filename: str, media_type: str, data: bytes) -> Artifact:
        if len(data) > self._max_bytes:
            raise ValueError("File is too large to store.")
        artifact = Artifact(
            secrets.token_urlsafe(24), filename, media_type, data, self._clock() + self._ttl
        )
        with self._lock:
            self._purge_expired()
            self._items[artifact.id] = artifact
            # Oldest first: stay inside both the item and total-size budgets.
            while len(self._items) > self._max_items or self._total_bytes() > self._max_bytes:
                self._items.popitem(last=False)
        return artifact

    def get(self, artifact_id: str) -> Artifact | None:
        with self._lock:
            self._purge_expired()
            return self._items.get(artifact_id)

    def _purge_expired(self) -> None:
        now = self._clock()
        for key in [k for k, item in self._items.items() if item.expires_at <= now]:
            del self._items[key]

    def _total_bytes(self) -> int:
        return sum(len(item.data) for item in self._items.values())


class BlobArtifacts:
    def __init__(self, settings: Settings, clock: Callable[[], float] = time.time):
        self.container = ContainerClient(
            account_url=settings.azure_storage_account_url,
            container_name=settings.azure_storage_container,
            credential=AzureSasCredential(settings.azure_storage_sas.get_secret_value()),
            retry_total=1,
            connection_timeout=5,
            read_timeout=15,
        )
        self._clock = clock
        self._ttl = DEFAULT_TTL_SECONDS

    def put(self, filename: str, media_type: str, data: bytes) -> Artifact:
        if len(data) > DEFAULT_MAX_BYTES:
            raise ValueError("File is too large to store.")
        item = Artifact(
            secrets.token_urlsafe(24), filename, media_type, data, self._clock() + self._ttl
        )
        self.container.upload_blob(
            f"exports/{item.id}",
            data,
            overwrite=False,
            metadata={"filename": quote(filename, safe=""), "expires_at": str(item.expires_at)},
            content_settings=ContentSettings(content_type=media_type),
        )
        return item

    def get(self, artifact_id: str) -> Artifact | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{32}", artifact_id):
            return None
        try:
            download = self.container.download_blob(f"exports/{artifact_id}")
            metadata = download.properties.metadata
            expires_at = float(metadata["expires_at"])
            if expires_at <= self._clock():
                return None
            return Artifact(
                artifact_id,
                unquote(metadata["filename"]),
                download.properties.content_settings.content_type,
                download.readall(),
                expires_at,
            )
        except ResourceNotFoundError:
            return None


artifact_owner: ContextVar[str | None] = ContextVar("artifact_owner", default=None)


class OwnedArtifacts:
    def __init__(self, backend: ArtifactBackend):
        self.backend = backend

    def put(self, filename: str, media_type: str, data: bytes) -> Artifact:
        owner = artifact_owner.get()
        if owner is None:
            raise ValueError("A guest session is required to create a document.")
        item = self.backend.put(f"{owner}~{filename}", media_type, data)
        return replace(item, filename=filename)

    def get_for_owner(self, owner: str, artifact_id: str) -> Artifact | None:
        item = self.backend.get(artifact_id)
        prefix = f"{owner}~"
        if item is None or not item.filename.startswith(prefix):
            return None
        return replace(item, filename=item.filename[len(prefix) :])


class UnavailableArtifacts:
    def put(self, filename: str, media_type: str, data: bytes) -> Artifact:
        raise ValueError("Document exports are unavailable on this deployment.")

    def get(self, artifact_id: str) -> Artifact | None:
        return None
