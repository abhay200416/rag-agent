from collections.abc import Iterator
from os import PathLike
from pathlib import Path
from typing import Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PageObject, PdfReader
from pypdf.errors import EmptyFileError, FileNotDecryptedError, PdfReadError, WrongPasswordError

from src.data_ingestion._validation import resolve_file_path, validate_regular_file
from src.logging import get_logger

logger = get_logger(__name__)

ExtractionMode = Literal["plain", "layout"]


class PdfLoader(BaseLoader):
    """Load a PDF file page-by-page into LangChain Documents for RAG pipelines."""

    def __init__(
        self,
        file_path: str | Path | PathLike[str],
        password: str | None = None,
        extraction_mode: ExtractionMode = "plain",
    ) -> None:
        self.file_path = resolve_file_path(file_path, logger)

        if password is not None and not isinstance(password, str):
            logger.error("Invalid password type: %s", type(password).__name__)
            raise TypeError("password must be a str or None")
        if extraction_mode not in ("plain", "layout"):
            logger.error("Invalid extraction_mode: %r", extraction_mode)
            raise ValueError("extraction_mode must be 'plain' or 'layout'")

        self.password = password
        self.extraction_mode: ExtractionMode = extraction_mode

    def lazy_load(self) -> Iterator[Document]:
        """Validate, open, and lazily yield one Document per non-empty page (1-based)."""
        validate_regular_file(self.file_path, logger)
        if self.file_path.stat().st_size == 0:
            logger.warning("Skipping empty PDF file: %s", self.file_path)
            return

        opened = self._open_reader()
        if opened is None:
            return
        reader, total_pages = opened
        if total_pages == 0:
            logger.warning("Skipping PDF with no pages: %s", self.file_path)
            return

        yielded = 0
        for page_number, page in enumerate(reader.pages, start=1):
            text = self._extract_page_text(page, page_number)
            normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            if not normalized.strip():
                logger.warning(
                    "Skipping empty or image-only page %d/%d in %s",
                    page_number,
                    total_pages,
                    self.file_path,
                )
                continue

            yielded += 1
            logger.debug(
                "Extracted page %d/%d from %s (%d chars)",
                page_number,
                total_pages,
                self.file_path,
                len(normalized),
            )
            yield Document(
                page_content=normalized,
                metadata={
                    "source": str(self.file_path),
                    "page": page_number,
                    "total_pages": total_pages,
                },
            )

        if yielded == 0:
            logger.warning(
                "No extractable text found in PDF %s (%d pages; file may be scanned/image-only)",
                self.file_path,
                total_pages,
            )
        else:
            logger.info(
                "Loaded %d/%d text pages from PDF %s",
                yielded,
                total_pages,
                self.file_path,
            )

    def _open_reader(self) -> tuple[PdfReader, int] | None:
        try:
            logger.debug("Opening PDF file: %s", self.file_path)
            reader = PdfReader(self.file_path, password=self.password)
            total_pages = len(reader.pages)
            return reader, total_pages
        except EmptyFileError:
            logger.warning("Skipping empty PDF file: %s", self.file_path)
            return None
        except WrongPasswordError:
            logger.error("Incorrect password for encrypted PDF: %s", self.file_path)
            raise
        except FileNotDecryptedError:
            logger.error("PDF is encrypted and requires a password: %s", self.file_path)
            raise
        except PdfReadError as exc:
            logger.error("Failed to parse PDF %s: %s", self.file_path, exc)
            raise
        except OSError as exc:
            logger.error("Failed to read PDF file %s: %s", self.file_path, exc)
            raise

    def _extract_page_text(self, page: PageObject, page_number: int) -> str:
        try:
            extracted = page.extract_text(extraction_mode=self.extraction_mode)
            return extracted or ""
        except (PdfReadError, ValueError, RuntimeError) as exc:
            logger.error(
                "Failed to extract text from %s page %d: %s",
                self.file_path,
                page_number,
                exc,
            )
            raise
