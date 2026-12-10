import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from src.data_ingestion.chunking import TextChunker
from src.data_ingestion.embedding import ChromaEmbeddingStore, build_embeddings
from src.data_ingestion.text import TextLoader


class FakeEmbeddings(Embeddings):
    """Deterministic local embeddings for testing Chroma storage without network calls."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [
            float(lower.count("python") + lower.count("rag")),
            float(lower.count("chroma") + lower.count("vector")),
            float(len(text)) / 1000.0 + 0.1,
        ]


def test_end_to_end_persist_reload_and_search(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    src_file = tmp_path / "notes.txt"
    src_file.write_text(
        "Python RAG pipelines store vector embeddings in ChromaDB.\n\n"
        "Cooking pasta requires boiling salted water.",
        encoding="utf-8",
    )
    chroma_dir = tmp_path / "chroma_store"
    chunks = TextLoader(src_file).load_and_split(TextChunker(chunk_size=70, chunk_overlap=10))
    fake = FakeEmbeddings()

    with caplog.at_level(logging.INFO, logger="src.data_ingestion.embedding"):
        with ChromaEmbeddingStore(
            collection_name="test_rag",
            persist_directory=chroma_dir,
            embeddings=fake,
        ) as store:
            ids = store.add_documents(chunks)
            assert len(ids) == len(chunks)
            assert store.count() == len(chunks)

            # Re-adding the same chunks is idempotent (upsert, no duplicates)
            store.add_documents(chunks)
            assert store.count() == len(chunks)

    assert "Stored" in caplog.text

    # Re-open from disk and verify persisted documents are searchable
    with ChromaEmbeddingStore(
        collection_name="test_rag",
        persist_directory=chroma_dir,
        embeddings=fake,
    ) as reopened:
        assert reopened.count() == len(chunks)
        hits = reopened.similarity_search("python vector chroma", k=1)
        assert len(hits) == 1
        assert "ChromaDB" in hits[0].page_content


def test_batching_metadata_sanitization_empty_skip_and_delete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs = [
        Document(page_content="First chunk", metadata={"source": Path("a.txt"), "drop": None}),
        Document(page_content="   \n\t ", metadata={"source": "empty.txt"}),
        Document(page_content="Second chunk", metadata={"tags": ["a", "b"]}),
        Document(page_content="Second chunk", metadata={"tags": ["a", "b"]}),
    ]

    with caplog.at_level(logging.WARNING, logger="src.data_ingestion.embedding"):
        with ChromaEmbeddingStore(
            collection_name="batch_col",
            embeddings=FakeEmbeddings(),
            batch_size=2,
        ) as store:
            ids = store.add_documents(iter(docs))
            assert len(ids) == 3
            assert len(set(ids)) == 3
            assert store.count() == 3

            store.delete([ids[0]])
            assert store.count() == 2

            assert store.add_documents([Document(page_content="   ")]) == []

    assert "Skipping empty document" in caplog.text


def test_build_embeddings_nvidia_without_leaking_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(
        embedding="nemotron-3.5-embed-8b",
        nvidia_api_key=SecretStr("nvapi-secret-value"),
    )

    with caplog.at_level(logging.INFO, logger="src.data_ingestion.embedding"):
        with (
            patch("src.data_ingestion.embedding.get_settings", return_value=fake_settings),
            patch("src.data_ingestion.embedding.NVIDIAEmbeddings") as mock_nv,
        ):
            mock_nv.return_value = FakeEmbeddings()
            client = build_embeddings()
            assert isinstance(client, Embeddings)
            mock_nv.assert_called_once_with(
                model="nemotron-3.5-embed-8b",
                api_key="nvapi-secret-value",
            )

    assert "nvapi-secret-value" not in caplog.text


def test_build_embeddings_errors(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.embedding"):
        with patch(
            "src.data_ingestion.embedding.get_settings",
            side_effect=RuntimeError("missing env"),
        ):
            with pytest.raises(RuntimeError):
                build_embeddings()
        with pytest.raises(ValueError):
            build_embeddings(model="  ", api_key="k")
        with pytest.raises(ValueError):
            build_embeddings(model="nemotron-3.5-embed-8b", api_key="  ")

    assert len(caplog.records) == 3


def test_store_validation_and_error_handling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file_not_dir = tmp_path / "not_a_dir.txt"
    file_not_dir.write_text("x", encoding="utf-8")

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.embedding"):
        with pytest.raises(ValueError):
            ChromaEmbeddingStore(collection_name="  ", embeddings=FakeEmbeddings())
        with pytest.raises(ValueError):
            ChromaEmbeddingStore(batch_size=0, embeddings=FakeEmbeddings())
        with pytest.raises(ValueError):
            ChromaEmbeddingStore(batch_size=True, embeddings=FakeEmbeddings())
        with pytest.raises(TypeError):
            ChromaEmbeddingStore(embeddings="bad")  # type: ignore[arg-type]
        with pytest.raises(NotADirectoryError):
            ChromaEmbeddingStore(persist_directory=file_not_dir, embeddings=FakeEmbeddings())

        with ChromaEmbeddingStore(collection_name="err_col", embeddings=FakeEmbeddings()) as store:
            with pytest.raises(TypeError):
                store.add_documents(Document(page_content="x"))  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.add_documents(["not-a-doc"])  # type: ignore[list-item]
            with pytest.raises(ValueError):
                store.add_documents([Document(page_content="a")], ids=["1", "2"])
            with pytest.raises(ValueError):
                store.add_documents(
                    [Document(page_content="a"), Document(page_content="b")],
                    ids=["dup", "dup"],
                )
            with pytest.raises(ValueError):
                store.similarity_search("  ")
            with pytest.raises(ValueError):
                store.similarity_search("ok", k=0)
            with pytest.raises(ValueError):
                store.delete([])

            with patch.object(
                store.vector_store,
                "add_documents",
                side_effect=RuntimeError("embed API down"),
            ):
                with pytest.raises(RuntimeError, match="embed API down"):
                    store.add_documents([Document(page_content="valid content")])

    assert "Failed to embed/store batch" in caplog.text
