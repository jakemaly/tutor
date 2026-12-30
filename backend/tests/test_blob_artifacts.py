from types import SimpleNamespace

from azure.core.exceptions import ResourceNotFoundError

from app.artifacts import BlobArtifacts, OwnedArtifacts, artifact_owner


class FakeContainer:
    def __init__(self):
        self.blobs = {}

    def upload_blob(self, name, data, **kwargs):
        self.blobs[name] = (data, kwargs["metadata"], kwargs["content_settings"].content_type)

    def download_blob(self, name):
        if name not in self.blobs:
            raise ResourceNotFoundError()
        data, metadata, media_type = self.blobs[name]
        return SimpleNamespace(
            properties=SimpleNamespace(
                metadata=metadata, content_settings=SimpleNamespace(content_type=media_type)
            ),
            readall=lambda: data,
        )


def test_shared_artifacts_are_owner_scoped_and_expire():
    container = FakeContainer()
    clock = [1000.0]
    first = BlobArtifacts.__new__(BlobArtifacts)
    first.container, first._clock, first._ttl = container, lambda: clock[0], 30
    second = BlobArtifacts.__new__(BlobArtifacts)
    second.container, second._clock, second._ttl = container, lambda: clock[0], 30
    token = artifact_owner.set("owner")
    try:
        item = OwnedArtifacts(first).put("notes.pdf", "application/pdf", b"pdf")
    finally:
        artifact_owner.reset(token)
    assert OwnedArtifacts(second).get_for_owner("owner", item.id) == item
    assert OwnedArtifacts(second).get_for_owner("other", item.id) is None
    clock[0] += 30
    assert OwnedArtifacts(second).get_for_owner("owner", item.id) is None
    assert second.get("missing") is None
