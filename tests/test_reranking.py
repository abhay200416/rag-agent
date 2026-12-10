import asyncio
import logging
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import SecretStr

from src.retrieval.reranking import (
    DEFAULT_RERANK_MODEL,
    DocumentReranker,
    LexicalReranker,
    build_reranker,
)


class FakeCompressor(BaseDocumentCompressor):
    """Deterministic local compressor that scores by query term overlap."""

    top_n: int = 5
    fail: bool = False

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        if self.fail:
            raise RuntimeError("rerank service unavailable")
        terms = set(query.lower().split())
        scored: list[tuple[Document, float]] = []
        for doc in documents:
            words = set(doc.page_content.lower().split())
            score = float(len(terms & words))
            scored.append((doc, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            doc.model_copy(update={"metadata": {**doc.metadata, "relevance_score": score}})
            for doc, score in scored[: self.top_n]
        ]


def test_rerank_compress_and_async_with_min_score(
    caplog: pytest.LogCaptureFixture,
) -> None:
    docs = [
        Document(page_content="Cooking pasta recipe", metadata={"source": "food"}),
        Document(page_content="   ", metadata={"source": "empty"}),
        Document(page_content="Vector database hybrid search", metadata={"source": "rag"}),
        Document(page_content="Hybrid search with reranking", metadata={"source": "rerank"}),
    ]

    reranker = DocumentReranker(FakeCompressor(), top_n=2, min_score=1.0)
    with caplog.at_level(logging.INFO, logger="src.retrieval.reranking"):
        ranked = reranker.rerank("hybrid search reranking", docs)

    assert len(ranked) == 2
    assert ranked[0].metadata["source"] == "rerank"
    assert ranked[0].metadata["relevance_score"] == 3.0
    assert ranked[1].metadata["source"] == "rag"
    assert "Skipping empty document" in caplog.text
    assert "Reranked 3 documents to 2 results" in caplog.text

    # Per-call top_n override + BaseDocumentCompressor sync/async compatibility
    top1 = reranker.rerank("hybrid search reranking", docs, top_n=1)
    assert len(top1) == 1
    assert reranker.compress_documents(docs, "hybrid search reranking") == ranked
    assert asyncio.run(reranker.acompress_documents(docs, "hybrid search reranking")) == ranked


def test_empty_documents_returns_empty_list(caplog: pytest.LogCaptureFixture) -> None:
    reranker = DocumentReranker(FakeCompressor())
    with caplog.at_level(logging.WARNING, logger="src.retrieval.reranking"):
        assert reranker.rerank("query", []) == []
        assert reranker.rerank("query", [Document(page_content="  \n ")]) == []
    assert "No non-empty documents provided" in caplog.text


def test_build_reranker_uses_settings_without_leaking_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(nvidia_api_key=SecretStr("nvapi-rerank-secret"))

    with caplog.at_level(logging.INFO, logger="src.retrieval.reranking"):
        with (
            patch("src.retrieval.reranking.get_settings", return_value=fake_settings),
            patch("src.retrieval.reranking.NVIDIARerank") as mock_rerank,
        ):
            mock_rerank.return_value = FakeCompressor()
            client = build_reranker(top_n=3)
            assert isinstance(client, BaseDocumentCompressor)
            mock_rerank.assert_called_once_with(
                model=DEFAULT_RERANK_MODEL,
                api_key="nvapi-rerank-secret",
                top_n=3,
                truncate="END",
            )

    assert "nvapi-rerank-secret" not in caplog.text
    assert "Initialized NVIDIARerank client" in caplog.text


def test_validation_and_error_logging(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.retrieval.reranking"):
        with pytest.raises(ValueError):
            build_reranker(top_n=0, api_key="k")
        with pytest.raises(ValueError):
            build_reranker(truncate="BAD", api_key="k")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            build_reranker(model="  ", api_key="k")
        with pytest.raises(ValueError):
            build_reranker(api_key="  ")
        with pytest.raises(TypeError):
            DocumentReranker("not-a-compressor")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            DocumentReranker(FakeCompressor(), top_n=-1)
        with pytest.raises(TypeError):
            DocumentReranker(FakeCompressor(), min_score=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            DocumentReranker(FakeCompressor(), min_score=float("nan"))

        reranker = DocumentReranker(FakeCompressor())
        with pytest.raises(ValueError):
            reranker.rerank("   ", [Document(page_content="x")])
        with pytest.raises(TypeError):
            reranker.rerank("ok", Document(page_content="x"))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            reranker.rerank("ok", ["not-a-doc"])  # type: ignore[list-item]

        failing = DocumentReranker(FakeCompressor(fail=True))
        with pytest.raises(RuntimeError, match="rerank service unavailable"):
            failing.rerank("ok", [Document(page_content="hello")])
        with pytest.raises(RuntimeError, match="rerank service unavailable"):
            asyncio.run(failing.acompress_documents([Document(page_content="hello")], "ok"))

    assert "Reranking failed for 1 documents" in caplog.text
    assert "Async reranking failed for 1 documents" in caplog.text


def test_lexical_reranker_and_fallback_on_410(caplog: pytest.LogCaptureFixture) -> None:
    calls = 0

    class GoneCompressor(BaseDocumentCompressor):
        top_n: int = 1

        def compress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks: Callbacks | None = None,
        ) -> Sequence[Document]:
            nonlocal calls
            calls += 1
            raise RuntimeError("[410] Gone endpoint")

    docs = [
        Document(page_content="Cooking pasta requires boiling water.", metadata={"source": "food"}),
        Document(
            page_content="The chunk size is 600 characters with 100 overlap.",
            metadata={"source": "spec"},
        ),
    ]
    reranker = DocumentReranker(
        GoneCompressor(),
        fallback_compressor=LexicalReranker(top_n=2),
        top_n=1,
    )

    with caplog.at_level(logging.WARNING, logger="src.retrieval.reranking"):
        first = reranker.rerank("chunk size 600", docs)
        second = asyncio.run(reranker.acompress_documents(docs, "chunk size 600"))

    assert len(first) == 1
    assert first[0].metadata["source"] == "spec"
    assert second == first
    # After [410], subsequent calls skip the dead primary endpoint
    assert calls == 1
    assert "using LexicalReranker fallback" in caplog.text

    with pytest.raises(TypeError):
        DocumentReranker(FakeCompressor(), fallback_compressor="bad")  # type: ignore[arg-type]


def test_async_410_fallback_and_min_score_drops_unscored() -> None:
    calls = 0

    class AsyncGoneCompressor(BaseDocumentCompressor):
        top_n: int = 2

        def compress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks: Callbacks | None = None,
        ) -> Sequence[Document]:
            raise NotImplementedError

        async def acompress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks: Callbacks | None = None,
        ) -> Sequence[Document]:
            nonlocal calls
            calls += 1
            raise RuntimeError("[410] Gone")

    docs = [
        Document(page_content="Chunk size is 600.", metadata={"source": "spec"}),
        Document(page_content="Unrelated text", metadata={"source": "other"}),
    ]
    reranker = DocumentReranker(
        AsyncGoneCompressor(),
        fallback_compressor=LexicalReranker(top_n=2),
        top_n=1,
    )
    first = asyncio.run(reranker.acompress_documents(docs, "chunk size 600"))
    second = asyncio.run(reranker.acompress_documents(docs, "chunk size 600"))
    assert calls == 1
    assert first == second
    assert first[0].metadata["source"] == "spec"

    class UnscoredCompressor(BaseDocumentCompressor):
        top_n: int = 5

        def compress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks: Callbacks | None = None,
        ) -> Sequence[Document]:
            return list(documents)

    strict = DocumentReranker(UnscoredCompressor(), min_score=0.5)
    assert strict.rerank("chunk", docs) == []
