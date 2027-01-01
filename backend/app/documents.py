"""Validated in-memory document sources for chat attachments."""

import io
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from uuid import UUID

from PIL import Image, ImageOps
from pypdf import PdfReader, apply_configuration

MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024
MAX_PDF_PAGES = 100
MAX_PDF_CHARACTERS = 200_000
MAX_PDF_SECONDS = 15
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
MAX_IMAGE_DIMENSION = 10_000
MAX_IMAGE_PIXELS = 20_000_000
MAX_JPEG_PIXELS = 64_000_000
# A normal progressive JPEG has about 10 scans. Thousands fit in a small file and decode slowly.
MAX_JPEG_SCANS = 100


@dataclass(frozen=True, slots=True)
class UploadedSource:
    id: str
    filename: str
    media_type: str
    data: bytes
    pages: tuple[str, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)


@lru_cache(maxsize=16)
def _pdf_pages(data: bytes) -> tuple[str, ...]:
    deadline = time.monotonic() + MAX_PDF_SECONDS

    def check_time(*_) -> None:
        if time.monotonic() > deadline:
            raise ValueError("This PDF takes too long to read. Save it again as a simpler PDF.")

    try:
        with apply_configuration(
            zlib_maximum_output_length=8 * 1024 * 1024,
            lzw_maximum_output_length=8 * 1024 * 1024,
            run_length_maximum_output_length=8 * 1024 * 1024,
            array_based_stream_maximum_output_length=8 * 1024 * 1024,
            stream_decoding_work_maximum_length=16 * 1024 * 1024,
            stream_parsing_work_maximum_count=200_000,
            page_tree_maximum_entries=1000,
            page_tree_maximum_page_entries=20_000,
            xform_maximum_invocations_per_extraction=1000,
        ):
            reader = PdfReader(io.BytesIO(data), strict=True)
            if reader.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported.")
            if not reader.pages or len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError("PDFs must contain between 1 and 100 pages.")
            pages_list = []
            characters = 0
            for page in reader.pages:
                content = page.get_contents()
                if content is not None and len(content.get_data()) > 8 * 1024 * 1024:
                    raise ValueError("PDF content is too large.")
                text = page.extract_text(visitor_operand_before=check_time) or ""
                # pypdf hides errors raised inside an embedded form.
                check_time()
                characters += len(text)
                if characters > MAX_PDF_CHARACTERS:
                    raise ValueError("PDF text must be 200,000 characters or fewer.")
                pages_list.append(text)
            return tuple(pages_list)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("The PDF could not be read.") from error


def create_source(source_id: str, filename: str, media_type: str, data: bytes) -> UploadedSource:
    """Validate file identity, size, type, and PDF structure before retaining bytes."""
    try:
        normalized_id = str(UUID(source_id))
    except ValueError as error:
        raise ValueError("Invalid attachment ID.") from error

    if not data:
        raise ValueError("The attachment is empty.")
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachments must be 4 MiB or smaller.")

    safe_filename = PurePosixPath(filename.replace("\\", "/")).name
    safe_filename = re.sub(r"[\x00-\x1f\x7f]", "", safe_filename).strip()
    if not safe_filename:
        raise ValueError("A filename is required.")

    if media_type == "application/pdf":
        if not data.startswith(b"%PDF-"):
            raise ValueError("The file does not appear to be a valid PDF.")
        pages = _pdf_pages(data)
    elif media_type in IMAGE_FORMATS:
        if media_type == "image/jpeg" and data.count(b"\xff\xda") > MAX_JPEG_SCANS:
            raise ValueError("Save the image again as a standard JPEG.")
        try:
            with Image.open(io.BytesIO(data), formats=[IMAGE_FORMATS[media_type]]) as image:
                width, height = image.size
                if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                    raise ValueError(
                        "Resize the image so each dimension is 10,000 pixels or smaller."
                    )
                if width * height > (
                    MAX_JPEG_PIXELS if media_type == "image/jpeg" else MAX_IMAGE_PIXELS
                ):
                    raise ValueError(
                        "Image resolution is too large. Resize it or save it as a smaller JPEG."
                    )
                # Pillow reports a JPEG with an embedded preview or gain map as animated.
                if media_type != "image/jpeg" and getattr(image, "is_animated", False):
                    raise ValueError("Animated images are not supported. Upload a still image.")
                image.verify()
            with Image.open(io.BytesIO(data), formats=[IMAGE_FORMATS[media_type]]) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    image.draft("RGB", (image.width // 2, image.height // 2))
                    image.load()
                    normalized = ImageOps.exif_transpose(image).convert("RGB")
                    output = io.BytesIO()
                    normalized.save(output, format="JPEG", quality=85)
                    data = output.getvalue()
                    if len(data) > MAX_ATTACHMENT_BYTES:
                        raise ValueError("Resize or compress the image to 4 MiB or smaller.")
                else:
                    image.load()
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError(
                "The file contents do not match the selected image type or are invalid."
            ) from error
        pages = ("",)
    else:
        raise ValueError("Only PDF, JPEG, PNG, and WebP files are supported.")

    return UploadedSource(
        id=normalized_id,
        filename=safe_filename,
        media_type=media_type,
        data=data,
        pages=pages,
    )
