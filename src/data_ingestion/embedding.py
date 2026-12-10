import hashlib
from collections.abc import Iterable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

from chromadb.api import ClientAPI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from src.config import get_settings
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_COLLECTION_NAME = "rag_documents"
DEFAULT_BATCH_SIZE = 100
MetadataPrimitive = str | int | float | bool


def build_embeddings(
    model: str | None = None,
    api_key: str | None = None,
) -> NVIDIAEmbeddings:
    """Create the configured NVIDIAEmbeddings client."""
    if model is None or api_key is None:
        try:
            settings = get_settings()
        except Exception as exc:
            logger.error("Failed to load application settings for embeddings: %s", exc)
            raise
        resolved_model = model if model is not None else settings.embedding
        resolved_key = (
            api_key if api_key is not None else settings.nvidia_api_key.get_secret_value()
        )
    else:
        resolved_model = model
        resolved_key = api_key

    if not isinstance(resolved_model, str) or not resolved_model.strip():
        logger.error("Invalid embedding model name: %r", resolved_model)
        raise ValueError("embedding model must be a non-empty string")
    resolved_model = resolved_model.strip()
    if not isinstance(resolved_key, str) or not resolved_key.strip():
        logger.error("Missing NVIDIA API key for embedding model '%s'", resolved_model)
        raise ValueError(f"NVIDIA API key is required for embedding model '{resolved_model}'")

    try:
        client = NVIDIAEmbeddings(model=resolved_model, api_key=resolved_key)
    except Exception as exc:
        logger.error("Failed to initialize NVIDIAEmbeddings for '%s': %s", resolved_model, exc)
        raise

    logger.info("Initialized NVIDIAEmbeddings client (model=%s)", resolved_model)
    return client


class ChromaEmbeddingStore:
    """Embed and persist RAG Document chunks in a ChromaDB collection."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        persist_directory: str | Path | PathLike[str] | None = None,
        embeddings: Embeddings | None = None,
        client: ClientAPI | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if not isinstance(collection_name, str) or not collection_name.strip():
            logger.error("Invalid collection_name: %r", collection_name)
            raise ValueError("collection_name must be a non-empty string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            logger.error("Invalid batch_size: %r", batch_size)
            raise ValueError("batch_size must be a positive integer")

        resolved_dir = self._resolve_persist_dir(persist_directory)
        if embeddings is not None and not isinstance(embeddings, Embeddings):
            logger.error("Invalid embeddings type: %s", type(embeddings).__name__)
            raise TypeError("embeddings must be an Embeddings instance or None")

        self.collection_name = collection_name.strip()
        self.persist_directory = resolved_dir
        self.batch_size = batch_size
        self.embeddings = embeddings if embeddings is not None else build_embeddings()

        try:
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(resolved_dir) if resolved_dir is not None else None,
                client=client,
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize Chroma collection '%s': %s",
                self.collection_name,
                exc,
            )
            raise

        logger.info(
            "Initialized ChromaEmbeddingStore (collection=%s, persist_directory=%s)",
            self.collection_name,
            resolved_dir if resolved_dir is not None else "in-memory",
        )

    def add_documents(
        self,
        documents: Iterable[Document],
        ids: Sequence[str] | None = None,
    ) -> list[str]:
        """Embed and upsert non-empty Document chunks into ChromaDB in batches."""
        docs_list = self._validate_documents(documents)
        explicit_ids = self._validate_ids(ids, len(docs_list)) if ids is not None else None

        clean_docs: list[Document] = []
        clean_ids: list[str] = []
        seen_auto_ids: dict[str, int] = {}

        for idx, doc in enumerate(docs_list):
            if not doc.page_content.strip():
                source = doc.metadata.get("source", f"index={idx}")
                logger.warning("Skipping empty document at index %d (%s)", idx, source)
                continue

            sanitized_meta = _sanitize_metadata(doc.metadata)
            clean_docs.append(Document(page_content=doc.page_content, metadata=sanitized_meta))

            if explicit_ids is not None:
                clean_ids.append(explicit_ids[idx])
            else:
                base_id = _deterministic_id(doc.page_content, sanitized_meta)
                occurrence = seen_auto_ids.get(base_id, 0)
                seen_auto_ids[base_id] = occurrence + 1
                clean_ids.append(base_id if occurrence == 0 else f"{base_id}:{occurrence}")

        if not clean_docs:
            logger.warning(
                "No non-empty documents to store in Chroma collection '%s'",
                self.collection_name,
            )
            return []

        stored_ids: list[str] = []
        for start in range(0, len(clean_docs), self.batch_size):
            end = start + self.batch_size
            batch_docs = clean_docs[start:end]
            batch_ids = clean_ids[start:end]
            try:
                added = self.vector_store.add_documents(batch_docs, ids=batch_ids)
                stored_ids.extend(added)
            except Exception as exc:
                logger.error(
                    "Failed to embed/store batch %d..%d in Chroma collection '%s': %s",
                    start,
                    start + len(batch_docs) - 1,
                    self.collection_name,
                    exc,
                )
                raise

        logger.info(
            "Stored %d document chunks in Chroma collection '%s'",
            len(stored_ids),
            self.collection_name,
        )
        return stored_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Search the ChromaDB collection for chunks most similar to query."""
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid similarity_search query: %r", query)
            raise ValueError("query must be a non-empty string")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            logger.error("Invalid similarity_search k: %r", k)
            raise ValueError("k must be a positive integer")

        try:
            results = self.vector_store.similarity_search(query=query, k=k, filter=filter)
            logger.debug(
                "Similarity search in '%s' returned %d results (k=%d)",
                self.collection_name,
                len(results),
                k,
            )
            return results
        except Exception as exc:
            logger.error(
                "Similarity search failed in Chroma collection '%s': %s",
                self.collection_name,
                exc,
            )
            raise

    def delete(self, ids: Sequence[str]) -> None:
        """Delete document chunks by ID from the ChromaDB collection."""
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence) or not ids:
            logger.error("Invalid ids for delete: %r", ids)
            raise ValueError("ids must be a non-empty sequence of strings")
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            logger.error("Invalid ID element in delete request")
            raise ValueError("all ids must be non-empty strings")

        try:
            self.vector_store.delete(ids=list(ids))
            logger.info(
                "Deleted %d document chunks from Chroma collection '%s'",
                len(ids),
                self.collection_name,
            )
        except Exception as exc:
            logger.error(
                "Failed to delete %d chunks from Chroma collection '%s': %s",
                len(ids),
                self.collection_name,
                exc,
            )
            raise

    def count(self) -> int:
        """Return the number of stored chunks in the ChromaDB collection."""
        try:
            return int(self.vector_store._collection.count())
        except Exception as exc:
            logger.error(
                "Failed to count documents in Chroma collection '%s': %s",
                self.collection_name,
                exc,
            )
            raise

    def get_documents(self) -> list[Document]:
        """Return all stored Documents in the ChromaDB collection for lexical indexing."""
        try:
            payload = self.vector_store._collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            logger.error(
                "Failed to fetch documents from Chroma collection '%s': %s",
                self.collection_name,
                exc,
            )
            raise

        raw_docs = payload.get("documents") or []
        raw_metas = payload.get("metadatas") or []
        docs: list[Document] = []
        for idx, content in enumerate(raw_docs):
            if not isinstance(content, str) or not content.strip():
                continue
            meta = raw_metas[idx] if idx < len(raw_metas) and isinstance(raw_metas[idx], dict) else {}
            docs.append(Document(page_content=content, metadata=dict(meta)))
        return docs

    def close(self) -> None:
        """Close the underlying ChromaDB client to release file locks."""
        client = getattr(self.vector_store, "_client", None)
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
                logger.debug("Closed Chroma client for collection '%s'", self.collection_name)
            except Exception as exc:
                logger.warning(
                    "Error closing Chroma client for collection '%s': %s",
                    self.collection_name,
                    exc,
                )

    def __enter__(self) -> "ChromaEmbeddingStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_persist_dir(
        self,
        persist_directory: str | Path | PathLike[str] | None,
    ) -> Path | None:
        if persist_directory is None:
            return None
        if isinstance(persist_directory, str) and not persist_directory.strip():
            logger.error("Invalid persist_directory: empty string")
            raise ValueError("persist_directory must be a non-empty path or None")
        try:
            path = Path(persist_directory)
        except TypeError as exc:
            logger.error(
                "Invalid persist_directory type %s: %s",
                type(persist_directory).__name__,
                exc,
            )
            raise TypeError("persist_directory must be a str, PathLike, or None") from exc

        if path.exists() and not path.is_dir():
            logger.error("persist_directory exists and is not a directory: %s", path)
            raise NotADirectoryError(
                f"persist_directory exists and is not a directory: {path}"
            )
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create persist_directory %s: %s", path, exc)
            raise
        return path

    def _validate_documents(self, documents: Iterable[Document]) -> list[Document]:
        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        docs_list = list(documents)
        for idx, doc in enumerate(docs_list):
            if not isinstance(doc, Document):
                logger.error("Invalid item at documents[%d]: %s", idx, type(doc).__name__)
                raise TypeError(f"documents[{idx}] must be a Document")
        return docs_list

    def _validate_ids(self, ids: Sequence[str], expected_len: int) -> list[str]:
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
            logger.error("Invalid ids container type: %s", type(ids).__name__)
            raise TypeError("ids must be a sequence of strings")
        if len(ids) != expected_len:
            logger.error("ids length (%d) does not match documents length (%d)", len(ids), expected_len)
            raise ValueError("ids length must match documents length")

        validated: list[str] = []
        seen: set[str] = set()
        for idx, doc_id in enumerate(ids):
            if not isinstance(doc_id, str) or not doc_id.strip():
                logger.error("Invalid id at ids[%d]: %r", idx, doc_id)
                raise ValueError(f"ids[{idx}] must be a non-empty string")
            if doc_id in seen:
                logger.error("Duplicate id in ids: %r", doc_id)
                raise ValueError(f"Duplicate document id: {doc_id!r}")
            seen.add(doc_id)
            validated.append(doc_id)
        return validated


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, MetadataPrimitive]:
    clean: dict[str, MetadataPrimitive] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        str_key = str(key)
        if isinstance(value, (str, int, float, bool)):
            clean[str_key] = value
        elif isinstance(value, Path):
            clean[str_key] = str(value)
        else:
            clean[str_key] = str(value)
    return clean


def _deterministic_id(page_content: str, metadata: dict[str, MetadataPrimitive]) -> str:
    hasher = hashlib.sha256()
    for part in (
        str(metadata.get("source", "")),
        str(metadata.get("page", "")),
        str(metadata.get("chunk_index", "")),
        page_content,
    ):
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()
