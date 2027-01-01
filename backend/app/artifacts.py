"""Short-lived in-memory store for generated files, so bytes never pass through the model."""

import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote, unquote

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import ContainerClient, ContentSettings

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
    def put(self, owner: str, filename: str, media_type: str, data: bytes) -> Artifact: ...

    def get(self, owner: str, artifact_id: str) -> Artifact | None: ...


class ArtifactStore:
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
        self._items: OrderedDict[tuple[str, str], Artifact] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, owner: str, filename: str, media_type: str, data: bytes) -> Artifact:
        if len(data) > self._max_bytes:
            raise ValueError("File is too large to store.")
        artifact = Artifact(
            secrets.token_urlsafe(24), filename, media_type, data, self._clock() + self._ttl
        )
        with self._lock:
            self._purge_expired()
            self._items[owner, artifact.id] = artifact
            # Oldest first: stay inside both the item and total-size budgets.
            while len(self._items) > self._max_items or self._total_bytes() > self._max_bytes:
                self._items.popitem(last=False)
        return artifact

    def get(self, owner: str, artifact_id: str) -> Artifact | None:
        with self._lock:
            self._purge_expired()
            return self._items.get((owner, artifact_id))

    def _purge_expired(self) -> None:
        now = self._clock()
        for key in [k for k, item in self._items.items() if item.expires_at <= now]:
            del self._items[key]

    def _total_bytes(self) -> int:
        return sum(len(item.data) for item in self._items.values())


class BlobArtifacts:
    def __init__(self, container: ContainerClient, clock: Callable[[], float] = time.time):
        self.container = container
        self._clock = clock

    def put(self, owner: str, filename: str, media_type: str, data: bytes) -> Artifact:
        expires_at = self._clock() + DEFAULT_TTL_SECONDS
        item = Artifact(secrets.token_urlsafe(24), filename, media_type, data, expires_at)
        self.container.upload_blob(
            f"exports/{owner}/{item.id}",
            data,
            metadata={"filename": quote(filename, safe=""), "expires_at": str(expires_at)},
            content_settings=ContentSettings(content_type=media_type),
        )
        return item

    def get(self, owner: str, artifact_id: str) -> Artifact | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{32}", artifact_id):
            return None
        try:
            download = self.container.download_blob(f"exports/{owner}/{artifact_id}")
        except ResourceNotFoundError:
            return None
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


class UnavailableArtifacts:
    def put(self, owner: str, filename: str, media_type: str, data: bytes) -> Artifact:
        raise ValueError("Document exports are unavailable on this deployment.")

    def get(self, owner: str, artifact_id: str) -> Artifact | None:
        return None
