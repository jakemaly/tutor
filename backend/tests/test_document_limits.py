import io
from uuid import uuid4

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from app.documents import create_source


def test_pdf_rejects_large_decompressed_content():
    writer = PdfWriter()
    page = writer.add_blank_page(width=100, height=100)
    stream = DecodedStreamObject()
    stream.set_data(b" " * (9 * 1024 * 1024))
    stream = stream.flate_encode()
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    with pytest.raises(ValueError):
        create_source(str(uuid4()), "large.pdf", "application/pdf", output.getvalue())


def test_ordinary_pdf_is_accepted():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    output = io.BytesIO()
    writer.write(output)
    data = output.getvalue()
    source = create_source(str(uuid4()), "document.pdf", "application/pdf", data)
    assert source.data == data
    assert source.page_count == 1


def test_pdf_page_limit_remains_100():
    writer = PdfWriter()
    for _ in range(101):
        writer.add_blank_page(width=100, height=100)
    output = io.BytesIO()
    writer.write(output)
    with pytest.raises(ValueError, match="100 pages"):
        create_source(str(uuid4()), "document.pdf", "application/pdf", output.getvalue())


def test_attachment_byte_limit_remains_4_mib():
    with pytest.raises(ValueError, match="4 MiB"):
        create_source(str(uuid4()), "photo.jpg", "image/jpeg", b"x" * (4 * 1024 * 1024 + 1))
