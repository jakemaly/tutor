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
    "image_format,media_type,size",
    [
        ("PNG", "image/png", (2, 2)),
        ("JPEG", "image/jpeg", (3508, 2480)),
        ("WEBP", "image/webp", (2, 2)),
    ],
)
def test_accepts_valid_images(image_format, media_type, size):
    data = image_bytes(image_format, size)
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


@pytest.mark.parametrize("size", [(6000, 4000), (8000, 6000), (6001, 4001)])
def test_phone_jpegs_are_downsampled(size):
    data = image_bytes("JPEG", size)
    source = create_source(str(uuid4()), "phone.jpg", "image/jpeg", data)
    with Image.open(io.BytesIO(source.data)) as image:
        assert image.format == "JPEG"
        assert image.width * image.height <= 20_000_000
        assert image.size == ((size[0] + 1) // 2, (size[1] + 1) // 2)
        image.load()
    assert len(source.data) <= 4 * 1024 * 1024


def test_downsampled_jpeg_preserves_orientation():
    output = io.BytesIO()
    image = Image.new("RGB", (6000, 4000), "red")
    exif = Image.Exif()
    exif[274] = 6
    image.save(output, format="JPEG", exif=exif)
    source = create_source(str(uuid4()), "phone.jpg", "image/jpeg", output.getvalue())
    with Image.open(io.BytesIO(source.data)) as normalized:
        assert normalized.size == (2000, 3000)
        assert normalized.getexif().get(274, 1) == 1


def test_oversized_jpeg_suggests_resizing():
    data = image_bytes("JPEG", (9000, 7200))
    with pytest.raises(ValueError, match="Resize"):
        create_source(str(uuid4()), "photo.jpg", "image/jpeg", data)


def test_truncated_phone_jpeg_is_rejected():
    data = image_bytes("JPEG", (6000, 4000))
    with pytest.raises(ValueError, match="invalid"):
        create_source(str(uuid4()), "photo.jpg", "image/jpeg", data[: len(data) // 2])


def test_jpeg_with_an_embedded_second_picture_is_accepted():
    data = image_bytes("MPO", (4000, 3000), animated=True)
    assert create_source(str(uuid4()), "phone.jpg", "image/jpeg", data).data == data


def test_jpeg_with_excessive_scans_is_rejected_before_decoding():
    output = io.BytesIO()
    Image.new("RGB", (100, 100), "red").save(output, format="JPEG", progressive=True)
    data = output.getvalue()
    scan = data[data.rindex(b"\xff\xda") : -2]
    with pytest.raises(ValueError, match="standard JPEG"):
        create_source(str(uuid4()), "scans.jpg", "image/jpeg", data[:-2] + scan * 100 + data[-2:])
