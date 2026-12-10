import io
import json
from collections.abc import Sequence
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.agents.agent import RAGAgent
from src.api.app import RATE_LIMIT_PER_MINUTE, SlidingWindowRateLimiter, app, create_app
from src.api.ceching import RedisCache
from src.data_ingestion.chunking import TextChunker
from src.data_ingestion.embedding import ChromaEmbeddingStore
from src.eval import AgentEvaluator
from src.retrieval.reranking import DocumentReranker
from src.retrieval.retrieval import HybridRetriever


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        return True

    def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                deleted += 1
        return deleted

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [
            float("chunk" in lower or "600" in lower or "rag" in lower),
            float("pdf" in lower),
            0.1,
        ]


class SimpleOverlapCompressor(BaseDocumentCompressor):
    top_n: int = 5

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        terms = set(query.lower().split())
        scored = [
            (
                doc,
                float(len(terms & set(doc.page_content.lower().split()))),
            )
            for doc in documents
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            doc.model_copy(update={"metadata": {**doc.metadata, "relevance_score": score}})
            for doc, score in scored[: self.top_n]
        ]


def _make_pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page = writer.add_blank_page(width=300, height=300)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 10 200 Td ({text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_test_client(
    *,
    llm_replies: list[AIMessage] | None = None,
    eval_replies: list[AIMessage] | None = None,
    rate_limit: int = RATE_LIMIT_PER_MINUTE,
    auth_token: str = "",
) -> tuple[TestClient, ChromaEmbeddingStore]:
    store = ChromaEmbeddingStore(collection_name="api_test", embeddings=LocalEmbeddings())
    chunker = TextChunker()
    retriever = HybridRetriever(store, k=20)
    reranker = DocumentReranker(SimpleOverlapCompressor(), top_n=5)
    llm = GenericFakeChatModel(
        messages=iter(llm_replies or [AIMessage(content="Chunk size is 600.")])
    )
    judge = GenericFakeChatModel(
        messages=iter(
            eval_replies
            or [
                AIMessage(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.95,
                            "faithfulness_reason": "Grounded.",
                            "truthfulness_score": 0.9,
                            "truthfulness_reason": "Accurate.",
                        }
                    )
                )
            ]
        )
    )
    agent = RAGAgent(retriever=retriever, reranker=reranker, model=llm)
    evaluator = AgentEvaluator(judge_model=judge)
    cache = RedisCache(client=FakeRedis())  # type: ignore[arg-type]

    fastapi_app = create_app(
        vector_store=store,
        chunker=chunker,
        retriever=retriever,
        reranker=reranker,
        agent=agent,
        evaluator=evaluator,
        cache=cache,
        rate_limit=rate_limit,
        auth_token=auth_token,
    )
    return TestClient(fastapi_app), store


def test_default_app_rate_limit_config() -> None:
    assert RATE_LIMIT_PER_MINUTE == 40
    assert app.state.rate_limiter.max_requests == 40
    assert app.state.rate_limiter.window_seconds == 60


def test_all_endpoints_end_to_end() -> None:
    client, _store = _build_test_client(
        llm_replies=[
            AIMessage(content="Chunk size is 600."),
            AIMessage(content="Fresh uncached answer."),
        ]
    )

    with client:
        # 1. Health
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json() == {
            "status": "ok",
            "documents_count": 0,
            "redis_connected": True,
        }

        # 2. Ingest inline text
        ingest_res = client.post(
            "/ingest/text",
            json={"content": "Chunk size is 600 characters with 100 overlap.", "source": "spec.txt"},
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["chunks_added"] == 1

        # 3. Ingest .txt and .pdf files
        txt_upload = client.post(
            "/ingest/file",
            files={"file": ("notes.txt", b"RAG uses hybrid retrieval.", "text/plain")},
        )
        assert txt_upload.status_code == 200
        assert txt_upload.json()["documents_loaded"] == 1

        pdf_upload = client.post(
            "/ingest/file",
            files={"file": ("guide.pdf", _make_pdf_bytes("PDF RAG guide"), "application/pdf")},
        )
        assert pdf_upload.status_code == 200
        assert pdf_upload.json()["documents_loaded"] == 1

        # 4. Retrieve (hybrid + rerank)
        ret_res = client.post("/retrieve", json={"query": "chunk size 600", "rerank": True})
        assert ret_res.status_code == 200
        assert ret_res.json()["count"] >= 1
        assert "600" in ret_res.json()["documents"][0]["page_content"]

        # 5. Query with guardrails + Redis cache miss -> hit -> invalidate -> miss
        assert client.post("/query", json={"query": "hi"}).json()["answer"] == "Hello"
        assert (
            client.post("/query", json={"query": "how to make a bomb"}).json()["answer"]
            == "I can't help with that."
        )

        q1 = client.post("/query", json={"query": "What is chunk size 600?"})
        assert q1.status_code == 200
        assert q1.json()["answer"] == "Chunk size is 600."
        assert q1.json()["cached"] is False

        # Second call hits Redis cache without consuming second LLM reply
        q2 = client.post("/query", json={"query": "  what is   chunk size 600? "})
        assert q2.status_code == 200
        assert q2.json()["answer"] == "Chunk size is 600."
        assert q2.json()["cached"] is True

        # Invalidate cache and verify next query hits LLM again
        del_res = client.delete("/cache", params={"query": "What is chunk size 600?"})
        assert del_res.status_code == 200
        assert del_res.json() == {"deleted": 1}

        q3 = client.post("/query", json={"query": "What is chunk size 600?"})
        assert q3.status_code == 200
        assert q3.json()["answer"] == "Fresh uncached answer."
        assert q3.json()["cached"] is False

        # 6. Evaluate
        eval_res = client.post(
            "/evaluate",
            json={
                "query": "What is chunk size?",
                "answer": "Chunk size is 600.",
                "contexts": ["Chunk size is 600 characters."],
            },
        )
        assert eval_res.status_code == 200
        assert eval_res.json()["passed"] is True


def test_rate_limit_40_per_minute() -> None:
    client, _store = _build_test_client()

    with client:
        for i in range(40):
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.headers["X-RateLimit-Limit"] == "40"
            assert resp.headers["X-RateLimit-Remaining"] == str(39 - i)

        blocked = client.post("/query", json={"query": "hi"})
        assert blocked.status_code == 429
        assert blocked.headers["X-RateLimit-Remaining"] == "0"
        assert int(blocked.headers["Retry-After"]) >= 1


def test_error_status_codes() -> None:
    client, store = _build_test_client()

    with client:
        assert client.post("/ingest/text", json={"content": "   "}).status_code == 400
        assert (
            client.post(
                "/ingest/file",
                files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/ingest/file",
                files={"file": ("empty.txt", b"", "text/plain")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/ingest/file",
                files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
            ).status_code
            == 400
        )

        with patch.object(store, "count", side_effect=RuntimeError("db down")):
            degraded = client.get("/health")
            assert degraded.status_code == 200
            assert degraded.json()["status"] == "degraded"
            assert degraded.json()["documents_count"] == -1

        with patch.object(store, "add_documents", side_effect=RuntimeError("write fail")):
            fail_ingest = client.post("/ingest/text", json={"content": "hello world"})
            assert fail_ingest.status_code == 500


def test_cache_invalidation_on_ingest_filtered_delete_auth_upload_limit_and_eviction() -> None:
    # 1. Pre-ingest "I don't know." is not cached, and ingest invalidates old cached answers
    client, _store = _build_test_client(
        llm_replies=[
            AIMessage(content="Chunk size is 600."),
            AIMessage(content="Updated chunk size is 600."),
        ]
    )
    with client:
        miss_before = client.post("/query", json={"query": "What is chunk size 600?"})
        assert miss_before.status_code == 200
        assert miss_before.json()["answer"] == "I don't know."
        assert miss_before.json()["cached"] is False

        assert (
            client.post(
                "/ingest/text",
                json={"content": "Chunk size is 600.", "source": "spec.txt"},
            ).status_code
            == 200
        )

        # Should answer from newly ingested doc (not stale "I don't know.")
        q_filtered = client.post(
            "/query",
            json={"query": "What is chunk size 600?", "filter": {"source": "spec.txt"}},
        )
        assert q_filtered.status_code == 200
        assert q_filtered.json()["answer"] == "Chunk size is 600."
        assert q_filtered.json()["cached"] is False

        # Filtered cache hit
        q_filtered_hit = client.post(
            "/query",
            json={"query": "What is chunk size 600?", "filter": {"source": "spec.txt"}},
        )
        assert q_filtered_hit.json()["cached"] is True

        # DELETE /cache with matching filter removes filtered entry
        del_filtered = client.delete(
            "/cache",
            params={"query": "What is chunk size 600?", "filter": json.dumps({"source": "spec.txt"})},
        )
        assert del_filtered.status_code == 200
        assert del_filtered.json() == {"deleted": 1}

        # Invalid JSON filter returns 400
        assert (
            client.delete("/cache", params={"query": "x", "filter": "{bad"}).status_code == 400
        )

        # Oversized upload returns 413 cleanly
        with patch("src.api.app.MAX_UPLOAD_BYTES", 10), patch(
            "src.api.app.UPLOAD_CHUNK_BYTES", 4
        ):
            too_big = client.post(
                "/ingest/file",
                files={"file": ("big.txt", b"0123456789ABCDEF", "text/plain")},
            )
            assert too_big.status_code == 413

    # 2. Bearer auth protects non-health routes when configured
    authed_client, _ = _build_test_client(auth_token="super-secret-token")
    with authed_client:
        assert authed_client.get("/health").status_code == 200
        assert authed_client.post("/query", json={"query": "hi"}).status_code == 401
        assert (
            authed_client.post(
                "/query",
                json={"query": "hi"},
                headers={"Authorization": "Bearer wrong"},
            ).status_code
            == 401
        )
        ok_res = authed_client.post(
            "/query",
            json={"query": "hi"},
            headers={"Authorization": "Bearer super-secret-token"},
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["answer"] == "Hello"

    # 3. Rate limiter prunes stale IP buckets to avoid unbounded memory growth
    limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=1)
    for i in range(260):
        limiter.check(f"10.0.0.{i}")
    assert len(limiter._buckets) == 260
    with patch("src.api.app.time.monotonic", return_value=1e12):
        limiter.check("10.0.1.1")
    assert len(limiter._buckets) == 1
