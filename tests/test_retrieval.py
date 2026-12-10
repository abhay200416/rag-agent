import asyncio
import logging
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.data_ingestion.embedding import ChromaEmbeddingStore
from src.retrieval.retrieval import DEFAULT_K, BM25Index, HybridRetriever


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings focused on semantic topic keywords for testing."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [
            float("database" in lower or "vector" in lower or "storage" in lower),
            float("recipe" in lower or "pasta" in lower or "cooking" in lower),
            0.1,
        ]


def test_bm25_ranking_exact_term_and_filter(caplog: pytest.LogCaptureFixture) -> None:
    docs = [
        Document(page_content="ChromaDB stores vector embeddings for RAG", metadata={"source": "a"}),
        Document(page_content="Error code ERR-404 occurs in gateway", metadata={"source": "b"}),
        Document(page_content="   ", metadata={"source": "empty"}),
        Document(page_content="ERR-404 retry backoff guide", metadata={"source": "c"}),
    ]

    with caplog.at_level(logging.WARNING, logger="src.retrieval.retrieval"):
        index = BM25Index(docs)

    assert len(index) == 3
    assert "Skipping empty" in caplog.text

    hits = index.search("ERR-404", k=2)
    assert len(hits) == 2
    assert all("ERR-404" in d.page_content for d in hits)

    filtered = index.search("ERR-404", k=5, filter={"source": "c"})
    assert len(filtered) == 1
    assert filtered[0].metadata["source"] == "c"

    assert index.search("nonexistent_token_xyz", k=3) == []


def test_hybrid_retriever_auto_loads_chroma_and_fuses_rrf(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs = [
        # Matches exact identifier "NEMOTRON-8B" (strong for BM25) AND semantic vector topic
        Document(
            page_content="Vector database storage uses NEMOTRON-8B embeddings.",
            metadata={"source": "spec.txt", "chunk_index": 0},
        ),
        # Strong semantic match, no exact identifier
        Document(
            page_content="Vector database storage scales horizontally.",
            metadata={"source": "arch.txt", "chunk_index": 0},
        ),
        # Unrelated cooking doc
        Document(
            page_content="Boil water for pasta cooking recipe.",
            metadata={"source": "food.txt", "chunk_index": 0},
        ),
    ]

    with ChromaEmbeddingStore(
        collection_name="hybrid_test",
        embeddings=KeywordEmbeddings(),
    ) as store:
        store.add_documents(docs)

        with caplog.at_level(logging.INFO, logger="src.retrieval.retrieval"):
            retriever = HybridRetriever(store, k=2, dense_weight=0.5, bm25_weight=0.5)
            results = retriever.retrieve("vector database NEMOTRON-8B")

        assert len(results) == 2
        # Top result appears in both dense and BM25 rankings so RRF puts it first
        assert "NEMOTRON-8B" in results[0].page_content
        assert results[1].metadata["source"] == "arch.txt"

        # BaseRetriever .invoke() and .ainvoke() compatibility
        invoked = retriever.invoke("vector database NEMOTRON-8B")
        ainvoked = asyncio.run(retriever.ainvoke("vector database NEMOTRON-8B"))
        assert invoked == results
        assert ainvoked == results

    assert "Indexed 3 documents in BM25" in caplog.text
    assert "Hybrid search returned 2 documents" in caplog.text


def test_hybrid_retriever_weights_and_empty_store(caplog: pytest.LogCaptureFixture) -> None:
    with ChromaEmbeddingStore(
        collection_name="empty_hybrid",
        embeddings=KeywordEmbeddings(),
    ) as empty_store:
        with caplog.at_level(logging.WARNING, logger="src.retrieval.retrieval"):
            retriever = HybridRetriever(empty_store)
            assert DEFAULT_K == 20
            assert retriever.k == 20
            assert retriever.retrieve("anything") == []
        assert "skipping dense search" in caplog.text

    # Pure BM25 mode (dense_weight=0) should not invoke vector_store.similarity_search
    mock_store = MagicMock()
    bm25_only = HybridRetriever(
        mock_store,
        documents=[Document(page_content="Exact BM25 match token", metadata={"source": "m"})],
        dense_weight=0.0,
        bm25_weight=1.0,
    )
    res = bm25_only.retrieve("token")
    assert len(res) == 1
    mock_store.similarity_search.assert_not_called()


def test_hybrid_retriever_validation_and_error_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR, logger="src.retrieval.retrieval"):
        with pytest.raises(TypeError):
            HybridRetriever(object())
        with pytest.raises(ValueError):
            HybridRetriever(MagicMock(), documents=[], k=0)
        with pytest.raises(ValueError):
            HybridRetriever(MagicMock(), documents=[], dense_weight=0.0, bm25_weight=0.0)
        with pytest.raises(ValueError):
            HybridRetriever(MagicMock(), documents=[], bm25_k1=0.0)
        with pytest.raises(ValueError):
            HybridRetriever(MagicMock(), documents=[], bm25_b=1.5)
        with pytest.raises(TypeError):
            BM25Index(["not-a-doc"])  # type: ignore[list-item]

        failing_store = MagicMock()
        failing_store.count.return_value = 2
        failing_store.similarity_search.side_effect = RuntimeError("chroma offline")
        retriever = HybridRetriever(
            failing_store,
            documents=[Document(page_content="hello world")],
        )
        with pytest.raises(ValueError):
            retriever.retrieve("   ")
        with pytest.raises(TypeError):
            retriever.retrieve("hello", filter=["bad"])  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="chroma offline"):
            retriever.retrieve("hello")

    assert "Dense similarity search failed" in caplog.text


def test_bm25_operator_filters_and_incremental_concurrent_indexing() -> None:
    import threading

    docs = [
        Document(page_content="alpha token one", metadata={"source": "a.txt", "page": 1}),
        Document(page_content="alpha token two", metadata={"source": "b.txt", "page": 2}),
        Document(page_content="alpha token three", metadata={"source": "c.txt", "page": 5}),
    ]
    index = BM25Index(docs)

    in_hits = index.search("alpha", k=5, filter={"source": {"$in": ["a.txt", "c.txt"]}})
    assert [d.metadata["source"] for d in in_hits] == ["a.txt", "c.txt"] or set(
        d.metadata["source"] for d in in_hits
    ) == {"a.txt", "c.txt"}

    range_hits = index.search("alpha", k=5, filter={"$and": [{"page": {"$gte": 2}}, {"source": {"$ne": "c.txt"}}]})
    assert [d.metadata["source"] for d in range_hits] == ["b.txt"]

    with pytest.raises(ValueError, match="Unsupported filter operator"):
        index.search("alpha", filter={"source": {"$regex": ".*"}})

    mock_store = MagicMock()
    mock_store.count.return_value = 0
    mock_store.similarity_search.return_value = []
    mock_store.get_documents.return_value = []
    retriever = HybridRetriever(mock_store, documents=[], dense_weight=0.0, bm25_weight=1.0)
    mock_store.get_documents.reset_mock()

    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            doc = Document(page_content=f"concurrent item_{idx}", metadata={"source": f"s{idx}"})
            retriever.index_documents([doc])
            # Duplicate call is idempotent
            retriever.index_documents([doc])
            retriever.retrieve(f"item_{idx}")
        except Exception as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    mock_store.get_documents.assert_not_called()
    assert len(retriever._bm25) == 12  # type: ignore[arg-type]
