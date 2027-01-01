import io
import time
from uuid import uuid4

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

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


def slow_pdf(pages, form_calls):
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    fonts = DictionaryObject({NameObject("/F"): writer._add_object(font)})
    resources = DictionaryObject({NameObject("/Font"): fonts})
    content = DecodedStreamObject()
    content.set_data(b"q 1 0 0 1 0 0 cm Q BT /F 9 Tf ET\n" * 3000)
    if form_calls:
        content[NameObject("/Type")] = NameObject("/XObject")
        content[NameObject("/Subtype")] = NameObject("/Form")
        content[NameObject("/Resources")] = resources
        forms = DictionaryObject({NameObject("/X"): writer._add_object(content)})
        resources = DictionaryObject({NameObject("/XObject"): forms})
        content = DecodedStreamObject()
        content.set_data(b"/X Do\n" * form_calls)
    reference = writer._add_object(content)
    for _ in range(pages):
        page = writer.add_blank_page(width=72, height=72)
        page[NameObject("/Contents")] = reference
        page[NameObject("/Resources")] = resources
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize("pages,form_calls", [(40, 0), (1, 40)])
def test_reading_a_pdf_has_one_time_limit(monkeypatch, pages, form_calls):
    monkeypatch.setattr("app.documents.MAX_PDF_SECONDS", 0.2)
    started = time.monotonic()
    with pytest.raises(ValueError, match="takes too long"):
        create_source(str(uuid4()), "slow.pdf", "application/pdf", slow_pdf(pages, form_calls))
    assert time.monotonic() - started < 1.5
