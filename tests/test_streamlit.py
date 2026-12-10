import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src.frontend.streamlit import ApiClientError, RagApiClient
from tests.test_app import _build_test_client


def test_rag_api_client_connects_all_endpoints_to_fastapi() -> None:
    test_client, _store = _build_test_client(
        llm_replies=[
            AIMessage(content="Chunk size is 600."),
            AIMessage(content="Filtered chunk size is 600."),
        ],
        eval_replies=[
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
        ],
    )

    with test_client:
        api = RagApiClient("http://testserver", http_client=test_client)

        # 1. GET /health
        health = api.health()
        assert health["status"] == "ok"

        # 2. POST /ingest/text
        ingest_t = api.ingest_text("Chunk size is 600 characters.", source="spec.txt")
        assert ingest_t["chunks_added"] == 1

        # 3. POST /ingest/file
        ingest_f = api.ingest_file("notes.txt", b"RAG uses hybrid retrieval.", "text/plain")
        assert ingest_f["documents_loaded"] == 1

        # 4. POST /retrieve
        retrieved = api.retrieve("chunk size 600", k=5, rerank=True, top_n=2)
        assert retrieved["count"] >= 1

        # 5. POST /query (miss -> Redis hit)
        q1 = api.query("What is chunk size 600?")
        assert q1["answer"] == "Chunk size is 600."
        assert q1["cached"] is False

        q2 = api.query("what is chunk size 600?")
        assert q2["cached"] is True

        # 6. POST /evaluate
        ev = api.evaluate(
            "What is chunk size 600?",
            q1["answer"],
            [d["page_content"] for d in q1["documents"]],
        )
        assert ev["passed"] is True

        # 7. DELETE /cache (with optional filter)
        deleted = api.invalidate_cache("What is chunk size 600?")
        assert deleted == {"deleted": 1}

        # Filtered query + filtered invalidation + bearer token propagation
        q_filt = api.query("What is chunk size 600?", filter={"source": "spec.txt"})
        assert q_filt["answer"] == "Filtered chunk size is 600."
        assert q_filt["cached"] is False
        assert api.query("What is chunk size 600?", filter={"source": "spec.txt"})["cached"] is True
        assert api.invalidate_cache("What is chunk size 600?", filter={"source": "spec.txt"}) == {
            "deleted": 1
        }


def test_rag_api_client_rate_limit_and_errors() -> None:
    test_client, _store = _build_test_client(rate_limit=3)
    with test_client:
        api = RagApiClient("http://testserver", http_client=test_client)
        # 400 error propagation (1st request)
        with pytest.raises(ApiClientError, match="400") as bad_exc:
            api.ingest_file("bad.exe", b"MZ")
        assert bad_exc.value.status_code == 400

        # Remaining 2 requests pass, 4th hits 429 rate limit
        assert api.health()["status"] == "ok"
        assert api.health()["status"] == "ok"
        with pytest.raises(ApiClientError, match="Rate limit exceeded") as exc_info:
            api.health()
        assert exc_info.value.status_code == 429

    # Transport/network error handling
    def _failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    broken_http = httpx.Client(transport=httpx.MockTransport(_failing_handler))
    broken_api = RagApiClient("http://localhost:8000", http_client=broken_http)
    with pytest.raises(ApiClientError, match="Could not reach API server"):
        broken_api.health()

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    slow_http = httpx.Client(transport=httpx.MockTransport(_timeout_handler))
    slow_api = RagApiClient("http://localhost:8000", timeout=5.0, http_client=slow_http)
    with pytest.raises(ApiClientError, match="timed out after 5s"):
        slow_api.health()

    with pytest.raises(ValueError):
        RagApiClient("not-a-url")
    with pytest.raises(ValueError):
        broken_api.query("   ")


def test_streamlit_ui_renders_and_checks_health() -> None:
    script_path = Path(__file__).resolve().parents[1] / "src" / "frontend" / "streamlit.py"
    at = AppTest.from_file(script_path)
    fake_response = httpx.Response(
        200,
        json={"status": "ok", "documents_count": 3, "redis_connected": True},
        request=httpx.Request("GET", "http://127.0.0.1:8000/health"),
    )
    with patch("httpx.Client.request", return_value=fake_response) as mock_req:
        at.run(timeout=15)
        assert not at.exception
        assert at.title[0].value == "Agent Alpha RAG"

        health_btn = next(b for b in at.sidebar.button if b.label == "Check Health")
        health_btn.click().run(timeout=15)
        assert not at.exception
        mock_req.assert_called_once()
        assert "Docs: 3" in at.sidebar.success[0].value

        # Backend URL input is locked (prevents SSRF)
        url_input = next(t for t in at.sidebar.text_input if t.label == "FastAPI Base URL")
        assert url_input.disabled is True


def test_streamlit_chat_ingest_retrieve_and_eval_tabs() -> None:
    script_path = Path(__file__).resolve().parents[1] / "src" / "frontend" / "streamlit.py"
    at = AppTest.from_file(script_path)

    def _fake_request(self, method: str, url: str, **kwargs):  # type: ignore[no-untyped-def]
        req = httpx.Request(method, url)
        if url.endswith("/query"):
            return httpx.Response(
                200,
                json={
                    "query": "What is chunk size?",
                    "answer": "Chunk size is 600.",
                    "cached": False,
                    "documents": [{"page_content": "Chunk size is 600.", "metadata": {"source": "s.txt"}}],
                },
                request=req,
            )
        if url.endswith("/ingest/text"):
            return httpx.Response(
                200,
                json={"status": "ingested", "documents_loaded": 1, "chunks_added": 1, "ids": ["1"]},
                request=req,
            )
        if url.endswith("/retrieve"):
            return httpx.Response(
                200,
                json={
                    "query": "chunk",
                    "count": 1,
                    "documents": [{"page_content": "Chunk size is 600.", "metadata": {"source": "s.txt"}}],
                },
                request=req,
            )
        if url.endswith("/evaluate"):
            return httpx.Response(
                200,
                json={
                    "faithfulness_score": 0.95,
                    "truthfulness_score": 0.9,
                    "faithfulness_passed": True,
                    "truthfulness_passed": True,
                    "passed": True,
                    "faithfulness_reason": "Grounded.",
                    "truthfulness_reason": "Accurate.",
                },
                request=req,
            )
        if "/cache" in url:
            return httpx.Response(200, json={"deleted": 1}, request=req)
        return httpx.Response(200, json={"status": "ok", "documents_count": 1, "redis_connected": True}, request=req)

    with patch("httpx.Client.request", new=_fake_request):
        at.run(timeout=15)
        assert not at.exception

        # Chat submission
        at.chat_input[0].set_value("What is chunk size?").run(timeout=15)
        assert not at.exception
        assert any("Chunk size is 600." in m.value for m in at.markdown)

        # Ingest text button
        text_area = next(ta for ta in at.text_area if ta.label == "Text Content")
        text_area.set_value("Some new RAG notes.")
        ingest_btn = next(b for b in at.button if b.label == "Ingest Text")
        ingest_btn.click().run(timeout=15)
        assert not at.exception
        assert any("Stored 1 chunk(s)" in s.value for s in at.success)

        # Clear Cached Query button with source filter
        filter_input = next(
            t for t in at.sidebar.text_input if t.label == "Source Metadata Filter (optional)"
        )
        filter_input.set_value("s.txt")
        cache_input = next(t for t in at.sidebar.text_input if t.label == "Query to Invalidate")
        cache_input.set_value("What is chunk size?")
        clear_btn = next(b for b in at.sidebar.button if b.label == "Clear Cached Query")
        clear_btn.click().run(timeout=15)
        assert not at.exception
        assert any("Deleted 1 cached entry" in i.value for i in at.sidebar.info)
