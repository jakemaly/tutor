import io
from uuid import uuid4

import pytest
from PIL import Image

from app.documents import create_source


def image_bytes(image_format, size=(2, 2), animated=False):
    output = io.BytesIO()
    image = Image.new("RGB", size, "red")
    options = (
        {"save_all": True, "append_images": [Image.new("RGB", size, "blue")]} if animated else {}
    )
    image.save(output, format=image_format, **options)
    return output.getvalue()


@pytest.mark.parametrize(
    "image_format,media_type",
    [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")],
)
def test_accepts_valid_images(image_format, media_type):
    data = image_bytes(image_format)
    assert create_source(str(uuid4()), "image", media_type, data).data == data


@pytest.mark.parametrize(
    "data,media_type",
    [
        (b"\x89PNG\r\n\x1a\nimage data", "image/png"),
        (image_bytes("PNG"), "image/jpeg"),
        (image_bytes("PNG")[:-12], "image/png"),
        (image_bytes("PNG", (10001, 1)), "image/png"),
        (image_bytes("PNG", (5000, 5000)), "image/png"),
        (image_bytes("PNG", animated=True), "image/png"),
        (image_bytes("WEBP", animated=True), "image/webp"),
    ],
)
def test_rejects_invalid_or_unsafe_images(data, media_type):
    with pytest.raises(ValueError):
        create_source(str(uuid4()), "image", media_type, data)
