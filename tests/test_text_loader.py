import asyncio
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data_ingestion.text import TextLoader


def test_load_utf8_with_bom_and_crlf(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(b"\xef\xbb\xbfLine one\r\nLine two\rLine three\n")

    with caplog.at_level(logging.INFO, logger="src.data_ingestion.text"):
        docs = TextLoader(file_path).load()

    assert len(docs) == 1
    assert docs[0].page_content == "Line one\nLine two\nLine three\n"
    assert docs[0].metadata == {"source": str(file_path), "encoding": "utf-8-sig"}
    assert "Loaded text document" in caplog.text


def test_lazy_load_and_aload(tmp_path: Path) -> None:
    file_path = tmp_path / "lazy.txt"
    file_path.write_text("Hello RAG", encoding="utf-8")

    loader = TextLoader(str(file_path))
    iterator = loader.lazy_load()
    docs = list(iterator)
    async_docs = asyncio.run(loader.aload())

    assert len(docs) == 1
    assert docs[0].page_content == "Hello RAG"
    assert async_docs == docs


@pytest.mark.parametrize("content", [b"", b"   \r\n\t  \n"])
def test_skip_empty_or_whitespace_file(
    tmp_path: Path, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(content)

    with caplog.at_level(logging.WARNING, logger="src.data_ingestion.text"):
        docs = TextLoader(file_path).load()

    assert docs == []
    assert "Skipping" in caplog.text


def test_missing_file_raises_and_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    missing = tmp_path / "does_not_exist.txt"

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(FileNotFoundError):
            TextLoader(missing).load()

    assert "File not found" in caplog.text


def test_directory_path_raises_and_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(IsADirectoryError):
            TextLoader(tmp_path).load()

    assert "Expected a file, got a directory" in caplog.text


def test_invalid_init_arguments() -> None:
    with pytest.raises(ValueError):
        TextLoader("   ")
    with pytest.raises(TypeError):
        TextLoader(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TextLoader("file.txt", encoding="  ")


def test_explicit_encoding_and_unknown_encoding(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file_path = tmp_path / "utf16.txt"
    file_path.write_bytes("RAG text — UTF-16".encode("utf-16"))

    docs = TextLoader(file_path, encoding="utf-16").load()
    assert docs[0].page_content == "RAG text — UTF-16"
    assert docs[0].metadata["encoding"] == "utf-16"

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(LookupError):
            TextLoader(file_path, encoding="not-a-real-encoding").load()
    assert "Unknown encoding" in caplog.text


def test_encoding_mismatch_and_autodetect(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file_path = tmp_path / "utf16_auto.txt"
    file_path.write_bytes("Autodetected UTF-16 content".encode("utf-16"))

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(UnicodeDecodeError):
            TextLoader(file_path).load()
    assert "Failed to decode" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="src.data_ingestion.text"):
        docs = TextLoader(file_path, autodetect_encoding=True).load()

    assert len(docs) == 1
    assert docs[0].page_content == "Autodetected UTF-16 content"
    assert "Autodetected encoding" in caplog.text


def test_binary_file_rejected(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ascii_nulls = tmp_path / "ascii_nulls.bin"
    ascii_nulls.write_bytes(b"header\x00payload")

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(ValueError, match="binary"):
            TextLoader(ascii_nulls).load()
    assert "binary" in caplog.text

    png_like = tmp_path / "image.bin"
    png_like.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with pytest.raises(ValueError, match="binary"):
            TextLoader(png_like, autodetect_encoding=True).load()
    assert "binary" in caplog.text


def test_permission_error_is_logged_and_reraised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file_path = tmp_path / "locked.txt"
    file_path.write_text("secret", encoding="utf-8")

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.text"):
        with patch.object(Path, "read_bytes", side_effect=PermissionError("Access denied")):
            with pytest.raises(PermissionError):
                TextLoader(file_path).load()

    assert "Failed to read text file" in caplog.text
