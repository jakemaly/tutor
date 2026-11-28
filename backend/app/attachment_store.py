"""Attachment storage boundary and a bounded single-host implementation."""

import threading
import time
from typing import Protocol

from app.documents import UploadedSource

MAX_ATTACHMENT_STORAGE_BYTES = 100 * 1024 * 1024
ATTACHMENT_TTL_SECONDS = 24 * 60 * 60


class AttachmentStorageFull(Exception):
    """The configured attachment store has reached its capacity."""


class AttachmentStorageUnavailable(Exception):
    """No storage suitable for this deployment is configured."""


class AttachmentStore(Protocol):
    """Storage contract; implementations must enforce capacity atomically on put."""

    def put(self, source: UploadedSource) -> None: ...
    def get(self, source_id: str) -> UploadedSource | None: ...
    def delete(self, source_id: str) -> None: ...


class UnavailableAttachmentStore:
    """Fail explicitly where process-local storage cannot serve subsequent requests."""

    def put(self, source: UploadedSource) -> None:
        raise AttachmentStorageUnavailable

    def get(self, source_id: str) -> UploadedSource | None:
        raise AttachmentStorageUnavailable

    def delete(self, source_id: str) -> None:
        raise AttachmentStorageUnavailable


class InMemoryAttachmentStore:
    """Temporary process-local store; entries expire after inactivity."""

    def __init__(
        self,
        *,
        max_bytes: int = MAX_ATTACHMENT_STORAGE_BYTES,
        ttl_seconds: int = ATTACHMENT_TTL_SECONDS,
    ):
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_seconds
        self._entries: dict[str, tuple[UploadedSource, float]] = {}
        self._lock = threading.Lock()

    def _expire(self, now: float) -> None:
        self._entries = {
            source_id: entry for source_id, entry in self._entries.items() if entry[1] > now
        }

    def put(self, source: UploadedSource) -> None:
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            total = sum(
                len(item.data) for key, (item, _) in self._entries.items() if key != source.id
            )
            if total + len(source.data) > self.max_bytes:
                raise AttachmentStorageFull
            self._entries[source.id] = (source, now + self.ttl_seconds)

    def get(self, source_id: str) -> UploadedSource | None:
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            entry = self._entries.get(source_id)
            if entry is None:
                return None
            self._entries[source_id] = (entry[0], now + self.ttl_seconds)
            return entry[0]

    def delete(self, source_id: str) -> None:
        with self._lock:
            self._entries.pop(source_id, None)
