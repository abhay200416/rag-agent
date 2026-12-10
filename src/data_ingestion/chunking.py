from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document

from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")


class TextChunker(BaseDocumentTransformer):
    """Recursively split text and Documents into overlapping chunks for RAG."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            logger.error("Invalid chunk_size type: %s", type(chunk_size).__name__)
            raise TypeError("chunk_size must be an int")
        if chunk_size <= 0:
            logger.error("Invalid chunk_size: %d", chunk_size)
            raise ValueError("chunk_size must be greater than 0")

        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            logger.error("Invalid chunk_overlap type: %s", type(chunk_overlap).__name__)
            raise TypeError("chunk_overlap must be an int")
        if chunk_overlap < 0:
            logger.error("Invalid chunk_overlap: %d", chunk_overlap)
            raise ValueError("chunk_overlap must be greater than or equal to 0")
        if chunk_overlap >= chunk_size:
            logger.error(
                "Invalid chunking config: chunk_overlap (%d) >= chunk_size (%d)",
                chunk_overlap,
                chunk_size,
            )
            raise ValueError("chunk_overlap must be less than chunk_size")

        if (
            isinstance(separators, (str, bytes))
            or not isinstance(separators, Sequence)
            or not separators
        ):
            logger.error("Invalid separators: %r", separators)
            raise ValueError("separators must be a non-empty sequence of strings")
        if any(not isinstance(sep, str) for sep in separators):
            logger.error("Invalid separator element in %r", separators)
            raise TypeError("all separators must be strings")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        sep_tuple = tuple(separators)
        self.separators = sep_tuple if "" in sep_tuple else (*sep_tuple, "")

    def split_text(self, text: str) -> list[str]:
        """Split a single string into non-empty chunks within chunk_size."""
        if not isinstance(text, str):
            logger.error("Invalid text type for chunking: %s", type(text).__name__)
            raise TypeError("text must be a str")

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized.strip():
            logger.warning("Skipping empty or whitespace-only text during chunking")
            return []

        chunks = self._split_recursive(normalized, self.separators)
        logger.debug(
            "Split text (%d chars) into %d chunks (chunk_size=%d, chunk_overlap=%d)",
            len(normalized),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def split_documents(self, documents: Iterable[Document]) -> list[Document]:
        """Split Documents into chunked Documents while preserving and enriching metadata."""
        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        chunked_docs: list[Document] = []
        doc_count = 0
        for idx, doc in enumerate(documents):
            doc_count += 1
            if not isinstance(doc, Document):
                logger.error("Invalid item at documents[%d]: %s", idx, type(doc).__name__)
                raise TypeError(f"documents[{idx}] must be a Document")

            text_chunks = self.split_text(doc.page_content)
            if not text_chunks:
                source = doc.metadata.get("source", f"index={idx}")
                logger.warning("Skipping document with no chunkable content: %s", source)
                continue

            total_chunks = len(text_chunks)
            for chunk_index, chunk_text in enumerate(text_chunks):
                metadata = dict(doc.metadata)
                metadata["chunk_index"] = chunk_index
                metadata["total_chunks"] = total_chunks
                chunked_docs.append(Document(page_content=chunk_text, metadata=metadata))

        if doc_count == 0:
            logger.warning("No documents provided for chunking")
            return []

        logger.info(
            "Chunked %d documents into %d chunks (chunk_size=%d, chunk_overlap=%d)",
            doc_count,
            len(chunked_docs),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunked_docs

    def transform_documents(
        self, documents: Iterable[Document], **kwargs: Any
    ) -> list[Document]:
        """Transform documents into chunks for LangChain transformer compatibility."""
        return self.split_documents(documents)

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        stripped = text.strip()
        if not stripped:
            return []
        if len(stripped) <= self.chunk_size:
            return [stripped]

        sep_index = len(separators) - 1
        sep = ""
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                sep = candidate
                sep_index = idx
                break

        if sep == "":
            return self._split_by_chars(stripped)

        remaining_seps = separators[sep_index + 1 :]
        parts = [part for part in text.split(sep) if part.strip()]
        return self._merge_parts(parts, sep, remaining_seps)

    def _merge_parts(
        self,
        parts: list[str],
        sep: str,
        remaining_seps: tuple[str, ...],
    ) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        sep_len = len(sep)

        for part in parts:
            if len(part) > self.chunk_size:
                if current:
                    chunks.append(sep.join(current).strip())
                    current = []
                    current_len = 0
                chunks.extend(self._split_recursive(part, remaining_seps))
                continue

            added_len = len(part) + (sep_len if current else 0)
            if current and current_len + added_len > self.chunk_size:
                chunks.append(sep.join(current).strip())
                while current and (
                    current_len > self.chunk_overlap
                    or current_len + sep_len + len(part) > self.chunk_size
                ):
                    removed = current.pop(0)
                    current_len -= len(removed) + (sep_len if current else 0)

            current.append(part)
            current_len += len(part) + (sep_len if len(current) > 1 else 0)

        if current:
            final_chunk = sep.join(current).strip()
            if final_chunk:
                chunks.append(final_chunk)

        return chunks

    def _split_by_chars(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks
