import asyncio
import hmac
import json
import math
import tempfile
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from src.agents.agent import FALLBACK_ANSWER, RAGAgent
from src.api.ceching import RedisCache
from src.config import get_settings
from src.data_ingestion.chunking import TextChunker
from src.data_ingestion.embedding import ChromaEmbeddingStore
from src.data_ingestion.pdf import PdfLoader
from src.data_ingestion.text import TextLoader
from src.eval import AgentEvaluator
from src.logging import get_logger
from src.retrieval.reranking import DocumentReranker
from src.retrieval.retrieval import HybridRetriever

logger = get_logger(__name__)

RATE_LIMIT_PER_MINUTE = 40
RATE_LIMIT_WINDOW_SECONDS = 60
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
ALLOWED_EXTENSIONS = frozenset({".txt", ".md", ".pdf"})


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_PER_MINUTE,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ) -> None:
        if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, int)
            or window_seconds <= 0
        ):
            raise ValueError("window_seconds must be a positive integer")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int, int]:
        """Record a request if under limit; return (allowed, remaining, retry_after)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            if len(self._buckets) > 256:
                stale_keys = [
                    key for key, b in self._buckets.items() if not b or b[-1] <= cutoff
                ]
                for key in stale_keys:
                    del self._buckets[key]

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, 0, retry_after

            bucket.append(now)
            remaining = self.max_requests - len(bucket)
            return True, remaining, 0


@dataclass
class AppServices:
    """Container holding RAG pipeline services for the FastAPI application."""

    vector_store: ChromaEmbeddingStore
    chunker: TextChunker
    retriever: HybridRetriever
    reranker: DocumentReranker
    agent: RAGAgent
    evaluator: AgentEvaluator
    cache: RedisCache


class IngestTextRequest(BaseModel):
    content: str = Field(min_length=1)
    source: str = Field(default="inline_text", min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    status: str
    documents_loaded: int
    chunks_added: int
    ids: list[str]


class DocumentPayload(BaseModel):
    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1)
    filter: dict[str, Any] | None = None
    rerank: bool = True
    top_n: int | None = Field(default=None, ge=1)


class RetrieveResponse(BaseModel):
    query: str
    count: int
    documents: list[DocumentPayload]


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    filter: dict[str, Any] | None = None
    use_cache: bool = True


class QueryResponse(BaseModel):
    query: str
    answer: str
    cached: bool
    documents: list[DocumentPayload]


class EvaluateRequest(BaseModel):
    query: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    contexts: list[str] = Field(default_factory=list)
    expected_answer: str | None = None
    trace_id: str | None = None


class EvaluateResponse(BaseModel):
    faithfulness_score: float
    truthfulness_score: float
    faithfulness_passed: bool
    truthfulness_passed: bool
    passed: bool
    faithfulness_reason: str
    truthfulness_reason: str


class HealthResponse(BaseModel):
    status: str
    documents_count: int
    redis_connected: bool


class CacheDeleteResponse(BaseModel):
    deleted: int


def _to_payloads(documents: list[Document]) -> list[DocumentPayload]:
    return [
        DocumentPayload(page_content=doc.page_content, metadata=dict(doc.metadata))
        for doc in documents
    ]


def _build_default_services(
    *,
    vector_store: ChromaEmbeddingStore | None = None,
    chunker: TextChunker | None = None,
    retriever: HybridRetriever | None = None,
    reranker: DocumentReranker | None = None,
    agent: RAGAgent | None = None,
    evaluator: AgentEvaluator | None = None,
    cache: RedisCache | None = None,
) -> AppServices:
    if vector_store is not None:
        store = vector_store
    else:
        persist_dir = get_settings().chroma_dir
        store = ChromaEmbeddingStore(persist_directory=persist_dir)
    resolved_chunker = chunker if chunker is not None else TextChunker()
    resolved_retriever = retriever if retriever is not None else HybridRetriever(store)
    resolved_reranker = reranker if reranker is not None else DocumentReranker()
    resolved_agent = (
        agent
        if agent is not None
        else RAGAgent(retriever=resolved_retriever, reranker=resolved_reranker)
    )
    resolved_evaluator = evaluator if evaluator is not None else AgentEvaluator()
    resolved_cache = cache if cache is not None else RedisCache(memory_fallback=True)
    return AppServices(
        vector_store=store,
        chunker=resolved_chunker,
        retriever=resolved_retriever,
        reranker=resolved_reranker,
        agent=resolved_agent,
        evaluator=resolved_evaluator,
        cache=resolved_cache,
    )


def _resolve_auth_token(explicit_token: str | None) -> str | None:
    if explicit_token is not None:
        return explicit_token.strip() or None
    try:
        secret = get_settings().api_auth_token
    except Exception:
        return None
    if secret is None:
        return None
    return secret.get_secret_value().strip() or None


def create_app(
    *,
    vector_store: ChromaEmbeddingStore | None = None,
    chunker: TextChunker | None = None,
    retriever: HybridRetriever | None = None,
    reranker: DocumentReranker | None = None,
    agent: RAGAgent | None = None,
    evaluator: AgentEvaluator | None = None,
    cache: RedisCache | None = None,
    rate_limit: int = RATE_LIMIT_PER_MINUTE,
    rate_window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    auth_token: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI RAG application with 40/min rate limiting."""
    limiter = SlidingWindowRateLimiter(
        max_requests=rate_limit,
        window_seconds=rate_window_seconds,
    )
    resolved_auth_token = _resolve_auth_token(auth_token)
    if resolved_auth_token is None:
        logger.warning("API authentication is disabled (API_AUTH_TOKEN not set)")

    def _init_services() -> AppServices:
        return _build_default_services(
            vector_store=vector_store,
            chunker=chunker,
            retriever=retriever,
            reranker=reranker,
            agent=agent,
            evaluator=evaluator,
            cache=cache,
        )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        services = getattr(fastapi_app.state, "services", None)
        if services is None:
            services = _init_services()
            fastapi_app.state.services = services
        try:
            if services.vector_store.count() == 0:
                services.cache.invalidate_all()
        except Exception as exc:
            logger.warning("Startup cache sync check failed: %s", exc)
        logger.info("FastAPI RAG application started")
        try:
            yield
        finally:
            services.cache.close()
            services.vector_store.close()
            logger.info("FastAPI RAG application shut down")

    fastapi_app = FastAPI(
        title="Agent Alpha RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.rate_limiter = limiter

    if all(
        dep is not None
        for dep in (vector_store, chunker, retriever, reranker, agent, evaluator, cache)
    ):
        fastapi_app.state.services = _init_services()

    def get_services(request: Request) -> AppServices:
        services = getattr(request.app.state, "services", None)
        if services is None:
            services = _init_services()
            request.app.state.services = services
        return services

    @fastapi_app.middleware("http")
    async def rate_limit_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        client_host = request.client.host if request.client is not None else "unknown"
        allowed, remaining, retry_after = limiter.check(client_host)
        headers = {
            "X-RateLimit-Limit": str(limiter.max_requests),
            "X-RateLimit-Remaining": str(remaining),
        }
        if not allowed:
            logger.warning(
                "Rate limit exceeded for client %s (%d/%ds)",
                client_host,
                limiter.max_requests,
                limiter.window_seconds,
            )
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Maximum 40 requests per minute."},
                headers={**headers, "Retry-After": str(retry_after)},
            )

        if resolved_auth_token is not None and request.url.path != "/health":
            auth_header = request.headers.get("Authorization", "")
            scheme, _, token = auth_header.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(token, resolved_auth_token):
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Invalid or missing bearer token"},
                    headers={**headers, "WWW-Authenticate": "Bearer"},
                )

        response = await call_next(request)
        for key, value in headers.items():
            response.headers[key] = value
        return response

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(services: AppServices = Depends(get_services)) -> HealthResponse:
        """Report vector store document count and Redis connectivity."""
        try:
            doc_count = services.vector_store.count()
        except Exception as exc:
            logger.error("Health check vector_store.count() failed: %s", exc)
            doc_count = -1

        redis_ok = services.cache.health_check()
        overall = "ok" if doc_count >= 0 and redis_ok else "degraded"
        return HealthResponse(
            status=overall,
            documents_count=doc_count,
            redis_connected=redis_ok,
        )

    @fastapi_app.post("/ingest/text", response_model=IngestResponse)
    def ingest_text(
        body: IngestTextRequest,
        services: AppServices = Depends(get_services),
    ) -> IngestResponse:
        """Chunk and store inline text into ChromaDB and refresh BM25."""
        if not body.content.strip():
            raise HTTPException(status_code=400, detail="content must not be empty")

        meta = {**body.metadata, "source": body.source.strip()}
        raw_doc = Document(page_content=body.content, metadata=meta)
        try:
            chunks = services.chunker.split_documents([raw_doc])
            if not chunks:
                raise HTTPException(status_code=400, detail="No chunkable text found in content")
            ids = services.vector_store.add_documents(chunks)
            _index_bm25_chunks(services.retriever, chunks)
            services.cache.invalidate_all()
        except HTTPException:
            raise
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid text ingestion request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Text ingestion failed: %s", exc)
            raise HTTPException(status_code=500, detail="Failed to ingest text") from exc

        logger.info("Ingested inline text '%s' (%d chunks)", body.source, len(ids))
        return IngestResponse(
            status="ingested",
            documents_loaded=1,
            chunks_added=len(ids),
            ids=ids,
        )

    @fastapi_app.post("/ingest/file", response_model=IngestResponse)
    async def ingest_file(
        file: UploadFile = File(...),
        services: AppServices = Depends(get_services),
    ) -> IngestResponse:
        """Load a .txt, .md, or .pdf upload, chunk it, and store embeddings in ChromaDB."""
        filename = Path(file.filename or "").name
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in ALLOWED_EXTENSIONS:
            logger.warning("Rejected unsupported upload filename: %r", file.filename)
            raise HTTPException(
                status_code=400,
                detail="Only .txt, .md, and .pdf files are supported",
            )

        tmp_path: Path | None = None
        try:
            total_bytes = 0
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail="Uploaded file exceeds 20 MB limit"
                        )
                    tmp.write(chunk)

            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")

            loaded_count, ids = await asyncio.to_thread(
                _ingest_file_sync,
                tmp_path,
                suffix,
                filename,
                services,
            )
        except HTTPException:
            raise
        except (ValueError, TypeError, UnicodeDecodeError, PdfReadError) as exc:
            logger.warning("Invalid file '%s' for ingestion: %s", filename, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("File ingestion failed for '%s': %s", filename, exc)
            raise HTTPException(status_code=500, detail="Failed to ingest file") from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        logger.info(
            "Ingested file '%s' (%d documents, %d chunks)",
            filename,
            loaded_count,
            len(ids),
        )
        return IngestResponse(
            status="ingested",
            documents_loaded=loaded_count,
            chunks_added=len(ids),
            ids=ids,
        )

    @fastapi_app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(
        body: RetrieveRequest,
        services: AppServices = Depends(get_services),
    ) -> RetrieveResponse:
        """Run hybrid retrieval (and optional reranking) without invoking the LLM."""
        try:
            docs = services.retriever.retrieve(body.query, k=body.k, filter=body.filter)
            if body.rerank and docs:
                docs = services.reranker.rerank(body.query, docs, top_n=body.top_n)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid retrieval request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Retrieval endpoint failed: %s", exc)
            raise HTTPException(status_code=500, detail="Retrieval failed") from exc

        return RetrieveResponse(
            query=body.query,
            count=len(docs),
            documents=_to_payloads(docs),
        )

    @fastapi_app.post("/query", response_model=QueryResponse)
    def query_agent(
        body: QueryRequest,
        services: AppServices = Depends(get_services),
    ) -> QueryResponse:
        """Answer a user query using guardrails, Redis cache, and the RAG agent."""
        try:
            guard_check = services.agent.guardrails.check_input(body.query)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid query request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not guard_check.allowed:
            return QueryResponse(
                query=body.query,
                answer=guard_check.response or "I don't know.",
                cached=False,
                documents=[],
            )

        if body.use_cache:
            cached = services.cache.get_response(body.query, filter=body.filter)
            if cached is not None:
                return QueryResponse(
                    query=body.query,
                    answer=cached.answer,
                    cached=True,
                    documents=_to_payloads(cached.documents),
                )

        try:
            result = services.agent.answer(body.query, filter=body.filter)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid query execution: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Query endpoint failed: %s", exc)
            raise HTTPException(status_code=500, detail="Failed to generate answer") from exc

        if body.use_cache and result.answer != FALLBACK_ANSWER and result.documents:
            services.cache.set_response(body.query, result, filter=body.filter)

        return QueryResponse(
            query=body.query,
            answer=result.answer,
            cached=False,
            documents=_to_payloads(result.documents),
        )

    @fastapi_app.post("/evaluate", response_model=EvaluateResponse)
    def evaluate_answer(
        body: EvaluateRequest,
        services: AppServices = Depends(get_services),
    ) -> EvaluateResponse:
        """Evaluate an answer for faithfulness and truthfulness."""
        try:
            eval_res = services.evaluator.evaluate(
                query=body.query,
                answer=body.answer,
                contexts=body.contexts,
                expected_answer=body.expected_answer,
                trace_id=body.trace_id,
            )
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid evaluation request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Evaluation endpoint failed: %s", exc)
            raise HTTPException(status_code=500, detail="Evaluation failed") from exc

        return EvaluateResponse(
            faithfulness_score=eval_res.faithfulness_score,
            truthfulness_score=eval_res.truthfulness_score,
            faithfulness_passed=eval_res.faithfulness_passed,
            truthfulness_passed=eval_res.truthfulness_passed,
            passed=eval_res.passed,
            faithfulness_reason=eval_res.faithfulness_reason,
            truthfulness_reason=eval_res.truthfulness_reason,
        )

    @fastapi_app.delete("/cache", response_model=CacheDeleteResponse)
    def invalidate_cache(
        query: str = Query(..., min_length=1),
        filter: str | None = Query(default=None),
        services: AppServices = Depends(get_services),
    ) -> CacheDeleteResponse:
        """Invalidate a cached RAG response by query string and optional JSON filter."""
        parsed_filter: dict[str, Any] | None = None
        if filter is not None and filter.strip():
            try:
                decoded = json.loads(filter)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="filter must be valid JSON") from exc
            if not isinstance(decoded, dict):
                raise HTTPException(status_code=400, detail="filter must be a JSON object")
            parsed_filter = decoded

        try:
            key = services.cache.make_key(query, filter=parsed_filter)
            deleted = services.cache.delete(key)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid cache invalidation request: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Cache invalidation failed: %s", exc)
            raise HTTPException(status_code=500, detail="Cache invalidation failed") from exc

        return CacheDeleteResponse(deleted=deleted)

    return fastapi_app


def _index_bm25_chunks(retriever: HybridRetriever, chunks: list[Document]) -> None:
    if callable(getattr(retriever, "index_documents", None)):
        retriever.index_documents(chunks)
    else:
        retriever.refresh_bm25()


def _ingest_file_sync(
    tmp_path: Path,
    suffix: str,
    filename: str,
    services: AppServices,
) -> tuple[int, list[str]]:
    loader = (
        PdfLoader(tmp_path)
        if suffix == ".pdf"
        else TextLoader(tmp_path, autodetect_encoding=True)
    )
    loaded_docs = loader.load()
    if not loaded_docs:
        raise HTTPException(status_code=400, detail="No extractable text found in file")

    cleaned_docs = [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "source": filename},
        )
        for doc in loaded_docs
    ]
    chunks = services.chunker.split_documents(cleaned_docs)
    ids = services.vector_store.add_documents(chunks)
    _index_bm25_chunks(services.retriever, chunks)
    services.cache.invalidate_all()
    return len(loaded_docs), ids


app = create_app()
