import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

if __package__ in (None, ""):
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)

import httpx
import streamlit as st

from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_API_TOKEN = os.getenv("API_AUTH_TOKEN") or None
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("API_TIMEOUT_SECONDS", "120.0"))
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0


class ApiClientError(RuntimeError):
    """Error raised when calling the FastAPI RAG backend fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RagApiClient:
    """Synchronous HTTP client connecting the Streamlit frontend to all FastAPI endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
        api_token: str | None = DEFAULT_API_TOKEN,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty URL")
        cleaned = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be a valid http:// or https:// URL")

        self.base_url = cleaned
        self.timeout = timeout
        self.api_token = api_token.strip() if isinstance(api_token, str) and api_token.strip() else None
        self._external_client = http_client
        self._owned_client: httpx.Client | None = None

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            timeout_cfg = httpx.Timeout(
                self.timeout,
                connect=min(DEFAULT_CONNECT_TIMEOUT_SECONDS, self.timeout),
            )
            self._owned_client = httpx.Client(timeout=timeout_cfg)
        return self._owned_client

    def health(self) -> dict[str, Any]:
        """Call GET /health."""
        return self._request("GET", "/health")

    def ingest_text(
        self,
        content: str,
        *,
        source: str = "inline_text",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call POST /ingest/text."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        payload = {
            "content": content,
            "source": source.strip() or "inline_text",
            "metadata": metadata or {},
        }
        return self._request("POST", "/ingest/text", json=payload)

    def ingest_file(
        self,
        filename: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """Call POST /ingest/file."""
        if not filename or not filename.strip():
            raise ValueError("filename must be non-empty")
        if not data:
            raise ValueError("file data must not be empty")
        return self._request(
            "POST",
            "/ingest/file",
            files={"file": (filename, data, content_type)},
        )

    def retrieve(
        self,
        query: str,
        *,
        k: int | None = None,
        filter: dict[str, Any] | None = None,
        rerank: bool = True,
        top_n: int | None = None,
    ) -> dict[str, Any]:
        """Call POST /retrieve."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        payload: dict[str, Any] = {
            "query": query.strip(),
            "rerank": rerank,
            "filter": filter,
        }
        if k is not None:
            payload["k"] = k
        if top_n is not None:
            payload["top_n"] = top_n
        return self._request("POST", "/retrieve", json=payload)

    def query(
        self,
        query: str,
        *,
        filter: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Call POST /query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        payload = {
            "query": query.strip(),
            "filter": filter,
            "use_cache": use_cache,
        }
        return self._request("POST", "/query", json=payload)

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        *,
        expected_answer: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Call POST /evaluate."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be a non-empty string")
        payload: dict[str, Any] = {
            "query": query.strip(),
            "answer": answer.strip(),
            "contexts": contexts,
        }
        if expected_answer and expected_answer.strip():
            payload["expected_answer"] = expected_answer.strip()
        if trace_id and trace_id.strip():
            payload["trace_id"] = trace_id.strip()
        return self._request("POST", "/evaluate", json=payload)

    def invalidate_cache(
        self,
        query: str,
        *,
        filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call DELETE /cache."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        params: dict[str, str] = {"query": query.strip()}
        if filter:
            params["filter"] = json.dumps(filter, sort_keys=True)
        return self._request("DELETE", "/cache", params=params)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = path if self._external_client is not None else f"{self.base_url}{path}"
        if self.api_token is not None:
            headers = dict(kwargs.pop("headers", {}) or {})
            headers.setdefault("Authorization", f"Bearer {self.api_token}")
            kwargs["headers"] = headers
        try:
            client = self._get_client()
            response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            logger.error("API request %s %s timed out after %.1fs: %s", method, path, self.timeout, exc)
            raise ApiClientError(
                f"API request to {self.base_url}{path} timed out after {self.timeout:.0f}s."
            ) from exc
        except httpx.RequestError as exc:
            logger.error("API request %s %s failed: %s", method, path, exc)
            raise ApiClientError(f"Could not reach API server at {self.base_url}: {exc}") from exc

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After", "60")
            logger.warning("API rate limit hit on %s %s (retry_after=%s)", method, path, retry_after)
            raise ApiClientError(
                f"Rate limit exceeded (40 requests/min). Try again in {retry_after}s.",
                status_code=429,
            )

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            logger.error("API error %d on %s %s: %s", response.status_code, method, path, detail)
            raise ApiClientError(
                f"API error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            logger.error("Invalid JSON response from %s %s: %s", method, path, exc)
            raise ApiClientError("API returned invalid JSON", status_code=response.status_code) from exc

        if not isinstance(data, dict):
            raise ApiClientError("Unexpected API response format", status_code=response.status_code)
        return data


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict) and "detail" in body:
            return str(body["detail"])
    except ValueError:
        pass
    return response.text or f"HTTP {response.status_code}"


def _build_filter(source_filter: str) -> dict[str, Any] | None:
    cleaned = source_filter.strip()
    return {"source": cleaned} if cleaned else None


def _render_documents(docs: list[dict[str, Any]]) -> None:
    if not docs:
        st.info("No documents returned.")
        return
    for idx, doc in enumerate(docs, start=1):
        meta = doc.get("metadata") or {}
        source = meta.get("source", "unknown")
        page = meta.get("page")
        score = meta.get("relevance_score")
        title_parts = [f"[{idx}] {source}"]
        if page is not None:
            title_parts.append(f"page {page}")
        if isinstance(score, (int, float)):
            title_parts.append(f"score={score:.3f}")
        with st.expander(" | ".join(title_parts)):
            st.write(doc.get("page_content", ""))
            st.json(meta)


def render_app() -> None:
    """Render the Streamlit RAG frontend connected to all FastAPI endpoints."""
    st.set_page_config(page_title="Agent Alpha RAG", layout="wide")
    st.title("Agent Alpha RAG")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_qa" not in st.session_state:
        st.session_state.last_qa = None

    with st.sidebar:
        st.header("Backend Connection")
        st.text_input("FastAPI Base URL", value=DEFAULT_API_URL, disabled=True)
        use_cache = st.checkbox("Use Redis Cache", value=True)
        source_filter = st.text_input("Source Metadata Filter (optional)")
        active_filter = _build_filter(source_filter)

        if "api_client" not in st.session_state:
            try:
                st.session_state.api_client = RagApiClient(DEFAULT_API_URL)
            except ValueError as exc:
                st.error(str(exc))
                return
        client: RagApiClient = st.session_state.api_client

        if st.button("Check Health", use_container_width=True):
            try:
                health = client.health()
                status_label = health.get("status", "unknown")
                if status_label == "ok":
                    st.success(
                        f"Status: {status_label} | Docs: {health.get('documents_count')} | "
                        f"Redis: {health.get('redis_connected')}"
                    )
                else:
                    st.warning(
                        f"Status: {status_label} | Docs: {health.get('documents_count')} | "
                        f"Redis: {health.get('redis_connected')}"
                    )
            except ApiClientError as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Cache Management")
        cache_query = st.text_input("Query to Invalidate")
        if st.button("Clear Cached Query", use_container_width=True):
            try:
                res = client.invalidate_cache(cache_query, filter=active_filter)
                st.info(f"Deleted {res.get('deleted', 0)} cached entry(s).")
            except (ApiClientError, ValueError) as exc:
                st.error(str(exc))
    tab_chat, tab_ingest, tab_retrieve, tab_eval = st.tabs(
        ["Chat", "Ingest", "Retrieve", "Evaluate"]
    )

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant":
                    badge = "Cached (Redis)" if msg.get("cached") else "Live"
                    st.caption(f"Source: {badge}")
                    if msg.get("documents"):
                        _render_documents(msg["documents"])

        prompt = st.chat_input("Ask a question about your documents...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            with st.chat_message("assistant"):
                try:
                    res = client.query(prompt, filter=active_filter, use_cache=use_cache)
                    answer = res.get("answer", "")
                    docs = res.get("documents", [])
                    cached = bool(res.get("cached", False))
                    st.write(answer)
                    st.caption(f"Source: {'Cached (Redis)' if cached else 'Live'}")
                    if docs:
                        _render_documents(docs)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "cached": cached,
                            "documents": docs,
                        }
                    )
                    st.session_state.last_qa = {
                        "query": prompt,
                        "answer": answer,
                        "contexts": [d.get("page_content", "") for d in docs],
                    }
                except (ApiClientError, ValueError) as exc:
                    st.error(str(exc))

        if st.session_state.last_qa is not None and st.button("Evaluate Last Answer"):
            last = st.session_state.last_qa
            try:
                ev = client.evaluate(last["query"], last["answer"], last["contexts"])
                _display_eval_metrics(ev)
            except (ApiClientError, ValueError) as exc:
                st.error(str(exc))

    with tab_ingest:
        col_file, col_text = st.columns(2)
        with col_file:
            st.subheader("Upload File (.txt, .md, .pdf)")
            uploaded = st.file_uploader("Choose a document", type=["txt", "md", "pdf"])
            if st.button("Ingest File"):
                if uploaded is None:
                    st.warning("Please upload a .txt, .md, or .pdf file first.")
                else:
                    try:
                        res = client.ingest_file(
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type or "application/octet-stream",
                        )
                        st.success(
                            f"Ingested {res.get('documents_loaded')} doc(s) into "
                            f"{res.get('chunks_added')} chunk(s)."
                        )
                    except (ApiClientError, ValueError) as exc:
                        st.error(str(exc))

        with col_text:
            st.subheader("Ingest Inline Text")
            text_source = st.text_input("Source Name", value="inline_text")
            text_content = st.text_area("Text Content", height=180)
            if st.button("Ingest Text"):
                try:
                    res = client.ingest_text(text_content, source=text_source)
                    st.success(f"Stored {res.get('chunks_added')} chunk(s) from '{text_source}'.")
                except (ApiClientError, ValueError) as exc:
                    st.error(str(exc))

    with tab_retrieve:
        st.subheader("Hybrid Search + Reranking")
        ret_query = st.text_input("Search Query")
        c1, c2, c3 = st.columns(3)
        ret_k = c1.number_input("Retrieval k", min_value=1, max_value=100, value=20)
        do_rerank = c2.checkbox("Enable Reranking", value=True)
        ret_top_n = c3.number_input("Rerank top_n", min_value=1, max_value=50, value=5)

        if st.button("Search"):
            try:
                res = client.retrieve(
                    ret_query,
                    k=int(ret_k),
                    filter=active_filter,
                    rerank=do_rerank,
                    top_n=int(ret_top_n),
                )
                st.write(f"Returned {res.get('count', 0)} document(s).")
                _render_documents(res.get("documents", []))
            except (ApiClientError, ValueError) as exc:
                st.error(str(exc))

    with tab_eval:
        st.subheader("Evaluate Faithfulness & Truthfulness")
        default_qa = st.session_state.last_qa or {"query": "", "answer": "", "contexts": []}
        ev_query = st.text_input("Question", value=default_qa["query"])
        ev_answer = st.text_area("Assistant Answer", value=default_qa["answer"], height=100)
        ev_contexts = st.text_area(
            "Contexts (one passage per line)",
            value="\n".join(default_qa["contexts"]),
            height=140,
        )
        ev_expected = st.text_input("Expected Reference Answer (optional)")

        if st.button("Run Evaluation"):
            ctx_list = [line.strip() for line in ev_contexts.splitlines() if line.strip()]
            try:
                ev = client.evaluate(
                    ev_query,
                    ev_answer,
                    ctx_list,
                    expected_answer=ev_expected or None,
                )
                _display_eval_metrics(ev)
            except (ApiClientError, ValueError) as exc:
                st.error(str(exc))


def _display_eval_metrics(ev: dict[str, Any]) -> None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Faithfulness", f"{ev.get('faithfulness_score', 0.0):.2f}")
    m2.metric("Truthfulness", f"{ev.get('truthfulness_score', 0.0):.2f}")
    m3.metric("Passed", "Yes" if ev.get("passed") else "No")
    st.caption(f"Faithfulness reason: {ev.get('faithfulness_reason', '')}")
    st.caption(f"Truthfulness reason: {ev.get('truthfulness_reason', '')}")


if __name__ == "__main__":
    render_app()
