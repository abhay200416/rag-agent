import asyncio
import io
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from pypdf import PdfWriter
from pypdf.errors import FileNotDecryptedError, PdfReadError, WrongPasswordError
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.data_ingestion.pdf import PdfLoader


def _make_pdf(pages_text: list[str | None], password: str | None = None) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in pages_text:
        page = writer.add_blank_page(width=300, height=300)
        if text is not None:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 10 200 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    if password is not None:
        writer.encrypt(password)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_load_multipage_pdf_skips_blank_page(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(_make_pdf(["Page one text", None, "Page three text"]))

    with caplog.at_level(logging.INFO, logger="src.data_ingestion.pdf"):
        docs = PdfLoader(pdf_path).load()

    assert len(docs) == 2
    assert docs[0].page_content == "Page one text"
    assert docs[0].metadata == {"source": str(pdf_path), "page": 1, "total_pages": 3}
    assert docs[1].page_content == "Page three text"
    assert docs[1].metadata == {"source": str(pdf_path), "page": 3, "total_pages": 3}
    assert "Skipping empty or image-only page 2/3" in caplog.text
    assert "Loaded 2/3 text pages from PDF" in caplog.text


def test_lazy_load_and_aload(tmp_path: Path) -> None:
    pdf_path = tmp_path / "lazy.pdf"
    pdf_path.write_bytes(_make_pdf(["Hello PDF RAG"]))

    loader = PdfLoader(str(pdf_path), extraction_mode="layout")
    docs = list(loader.lazy_load())
    async_docs = asyncio.run(loader.aload())

    assert len(docs) == 1
    assert "Hello PDF RAG" in docs[0].page_content
    assert async_docs == docs


def test_empty_file_and_scanned_pdf(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")

    with caplog.at_level(logging.WARNING, logger="src.data_ingestion.pdf"):
        assert PdfLoader(empty_pdf).load() == []
    assert "Skipping empty PDF file" in caplog.text

    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(_make_pdf([None, None]))

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.data_ingestion.pdf"):
        assert PdfLoader(scanned_pdf).load() == []
    assert "No extractable text found in PDF" in caplog.text


def test_encrypted_pdf_handling(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pdf_path = tmp_path / "secret.pdf"
    pdf_path.write_bytes(_make_pdf(["Top secret text"], password="correct-password"))

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with pytest.raises(FileNotDecryptedError):
            PdfLoader(pdf_path).load()
    assert "encrypted" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with pytest.raises(WrongPasswordError):
            PdfLoader(pdf_path, password="wrong-password").load()
    assert "Incorrect password" in caplog.text
    assert "wrong-password" not in caplog.text

    docs = PdfLoader(pdf_path, password="correct-password").load()
    assert len(docs) == 1
    assert docs[0].page_content == "Top secret text"


def test_corrupt_pdf_missing_and_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a valid pdf")

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with pytest.raises(PdfReadError):
            PdfLoader(corrupt).load()
    assert "Failed to parse PDF" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with pytest.raises(FileNotFoundError):
            PdfLoader(tmp_path / "missing.pdf").load()
    assert "File not found" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with pytest.raises(IsADirectoryError):
            PdfLoader(tmp_path).load()
    assert "Expected a file, got a directory" in caplog.text


def test_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        PdfLoader("  ")
    with pytest.raises(TypeError):
        PdfLoader(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PdfLoader("doc.pdf", password=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PdfLoader("doc.pdf", extraction_mode="invalid")  # type: ignore[arg-type]


def test_page_extraction_error_and_os_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pdf_path = tmp_path / "broken_page.pdf"
    pdf_path.write_bytes(_make_pdf(["Page one"]))

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with patch("pypdf._page.PageObject.extract_text", side_effect=PdfReadError("bad stream")):
            with pytest.raises(PdfReadError):
                PdfLoader(pdf_path).load()
    assert "page 1" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.pdf"):
        with patch("src.data_ingestion.pdf.PdfReader", side_effect=PermissionError("Access denied")):
            with pytest.raises(PermissionError):
                PdfLoader(pdf_path).load()
    assert "Failed to read PDF file" in caplog.text
