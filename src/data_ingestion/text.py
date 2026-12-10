from collections.abc import Iterator
from os import PathLike
from pathlib import Path

from charset_normalizer import from_bytes, is_binary
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from src.data_ingestion._validation import resolve_file_path, validate_regular_file
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_ENCODING = "utf-8-sig"


class TextLoader(BaseLoader):
    """Load a plain-text file into a LangChain Document for RAG pipelines."""

    def __init__(
        self,
        file_path: str | Path | PathLike[str],
        encoding: str | None = None,
        autodetect_encoding: bool = False,
    ) -> None:
        resolved = resolve_file_path(file_path, logger)

        if encoding is not None and (not isinstance(encoding, str) or not encoding.strip()):
            logger.error("Invalid encoding value: %r", encoding)
            raise ValueError("encoding must be a non-empty string when provided")

        self.file_path = resolved
        self.encoding = encoding.strip() if encoding is not None else None
        self.autodetect_encoding = autodetect_encoding

    def lazy_load(self) -> Iterator[Document]:
        """Validate, read, decode, and yield a single Document (skipping empty files)."""
        validate_regular_file(self.file_path, logger)
        raw = self._read_bytes()
        if not raw:
            logger.warning("Skipping empty text file: %s", self.file_path)
            return

        text, used_encoding = self._decode_bytes(raw)
        if "\x00" in text:
            logger.error("File contains null bytes and appears binary: %s", self.file_path)
            raise ValueError(f"File appears to be binary, not plain text: {self.file_path}")

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized.strip():
            logger.warning("Skipping whitespace-only text file: %s", self.file_path)
            return

        logger.info(
            "Loaded text document %s (%d chars, encoding=%s)",
            self.file_path,
            len(normalized),
            used_encoding,
        )
        yield Document(
            page_content=normalized,
            metadata={"source": str(self.file_path), "encoding": used_encoding},
        )

    def _read_bytes(self) -> bytes:
        try:
            logger.debug("Reading text file: %s", self.file_path)
            return self.file_path.read_bytes()
        except OSError as exc:
            logger.error("Failed to read text file %s: %s", self.file_path, exc)
            raise

    def _decode_bytes(self, raw: bytes) -> tuple[str, str]:
        if self.encoding is not None:
            try:
                return raw.decode(self.encoding), self.encoding
            except LookupError:
                logger.error("Unknown encoding '%s' for file %s", self.encoding, self.file_path)
                raise
            except UnicodeDecodeError as exc:
                logger.error(
                    "Failed to decode %s with encoding '%s': %s",
                    self.file_path,
                    self.encoding,
                    exc,
                )
                raise

        try:
            return raw.decode(DEFAULT_ENCODING), DEFAULT_ENCODING
        except UnicodeDecodeError as exc:
            if not self.autodetect_encoding:
                logger.error(
                    "Failed to decode %s as %s (specify encoding or set autodetect_encoding=True): %s",
                    self.file_path,
                    DEFAULT_ENCODING,
                    exc,
                )
                raise

        if is_binary(raw):
            logger.error("File appears to be binary, not plain text: %s", self.file_path)
            raise ValueError(f"File appears to be binary, not plain text: {self.file_path}")

        match = from_bytes(raw).best()
        if match is None:
            logger.error("Could not autodetect encoding for %s", self.file_path)
            raise UnicodeDecodeError(
                "autodetect",
                raw,
                0,
                len(raw),
                f"Could not autodetect text encoding for {self.file_path}",
            )

        logger.info("Autodetected encoding '%s' for %s", match.encoding, self.file_path)
        return str(match), match.encoding
