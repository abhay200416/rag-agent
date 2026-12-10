# Agent Alpha

Retrieval-Augmented Generation (RAG) system using ChromaDB and Okapi BM25 hybrid search, NVIDIA reranking, input and output guardrails, primary Gemini synthesis with NVIDIA fallback, Langfuse tracing, Redis response caching, faithfulness and truthfulness evaluation, a rate-limited FastAPI backend, and a Streamlit UI.

## Architecture

```text
  .txt/.md/.pdf --> TextLoader / PdfLoader --> TextChunker (600 / 100) --> ChromaEmbeddingStore (NVIDIAEmbeddings)
                                                                                 |
                                                                                 v
  User Query --> FastAPI (40 req/min) --> Guardrails --> RedisCache ------> HybridRetriever (k=20, RRF)
                       ^                     |               |                   |
                       |                     v (greet/block) | (hit)             v
                 Streamlit UI           "Hello" / Refusal    +------------> DocumentReranker (top_n=5)
                                                                                 |
                                                                                 v
                                                     RAGAgent (Gemini MODEL_1 -> NVIDIA MODEL_2 fallback)
                                                        |                        |
                                                        v                        v
                                               Langfuse Traces          AgentEvaluator (Faithfulness / Truthfulness)
```

## Project structure

- Configuration and logging:
  - `src/config.py`: `Settings` (`pydantic-settings`) loaded from `.env` via `get_settings()`.
  - `src/logging.py`: `setup_logging()` and `get_logger()`.
- Data ingestion (`src/data_ingestion/`):
  - `src/data_ingestion/_validation.py`: shared path and regular-file validation helpers.
  - `src/data_ingestion/text.py`: `TextLoader` (`utf-8-sig` default, optional `charset_normalizer` detection, binary-file rejection, newline normalization).
  - `src/data_ingestion/pdf.py`: `PdfLoader` (page-by-page `pypdf` extraction, password support, blank and scanned page handling).
  - `src/data_ingestion/chunking.py`: `TextChunker` (`chunk_size=600`, `chunk_overlap=100`, recursive separator splitting).
  - `src/data_ingestion/embedding.py`: `build_embeddings()` (`NVIDIAEmbeddings`) and `ChromaEmbeddingStore` (batched deterministic upserts, metadata sanitization, `similarity_search`, `get_documents`).
- Retrieval and reranking (`src/retrieval/`):
  - `src/retrieval/retrieval.py`: `BM25Index` and `HybridRetriever` (`k=20`, `candidate_multiplier=2`, weighted Reciprocal Rank Fusion with `rrf_k=60`).
  - `src/retrieval/reranking.py`: `build_reranker()` and `DocumentReranker` (`NVIDIARerank`, `top_n=5`, optional `min_score`).
- Agent, guardrails, and evaluation:
  - `src/guardrails.py`: `Guardrails` (blocks harmful input and output with `"I can't help with that."`, replies `"Hello"` to standalone greetings).
  - `src/agents/agent.py`: `RAGAgent` (`MODEL_1` Gemini primary via `build_chat_model()`, `MODEL_2` NVIDIA fallback via `build_fallback_chat_model()`, `"I don't know."` when no relevant context exists, and Langfuse tracing via `build_langfuse_client()`).
  - `src/eval.py`: `AgentEvaluator` (LLM judge and deterministic checks for faithfulness and truthfulness, with optional Langfuse score reporting).
- API, caching, and frontend:
  - `src/api/ceching.py`: `build_redis_client()` and `RedisCache` (uses `redis_db` from `.env`, versioned namespace invalidation on ingestion, bounded in-memory fallback).
  - `src/api/app.py`: FastAPI `create_app()` and `app` with a global 40 requests/minute `SlidingWindowRateLimiter` and optional Bearer token auth.
  - `src/frontend/streamlit.py`: `RagApiClient` and Streamlit UI (`Chat`, `Ingest`, `Retrieve`, `Evaluate`, sidebar health check, and cache invalidation).
- Tests (`tests/`): unit and integration tests for each module.

## Quick start

### 1. Prerequisites

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Running Redis server (default `redis://localhost:6379`), for example via Docker:
  ```powershell
  docker run -d --name agent-alpha-redis -p 6379:6379 --restart unless-stopped redis:7-alpine
  ```

### 2. Install dependencies

```powershell
uv sync
```

### 3. Configure `.env`

`Settings` in `src/config.py` reads `.env` and requires these keys (`redis_db` must use `redis://`, `rediss://`, or `unix://`):

```env
name="agent-alpha"
version="0.1.0"
type="production"
log_level="INFO"

# API keys
GOOGLE_API_KEY="..."
NVIDIA_API_KEY="..."

# Models
EMBEDDING="nvidia/nemotron-3.5-embed-8b"
MODEL_1="gemini-3.5-flash-lite"
MODEL_2="nvidia/nemotron-3-ultra-550b-a55b"

# Storage and cache
redis_db="redis://localhost:6379"
chroma_dir="data/chroma"

# Optional API Bearer token (recommended outside localhost)
# API_AUTH_TOKEN="..."

# Observability (Langfuse)
LANGFUSE_SECRET_KEY="sk-lf-..."
LANGFUSE_PUBLIC_KEY="pk-lf-..."
LANGFUSE_BASE_URL="https://jp.cloud.langfuse.com"
```

### 4. Start the FastAPI backend

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

OpenAPI docs run at `http://127.0.0.1:8000/docs`.

### 5. Start the Streamlit frontend

In a second terminal:

```powershell
.venv\Scripts\python.exe -m streamlit run src/frontend/streamlit.py
```

By default the frontend connects to `http://127.0.0.1:8000`. Set the `API_BASE_URL` environment variable to point it elsewhere.

## API endpoints

`SlidingWindowRateLimiter` caps every client IP at 40 requests per minute across all endpoints (`429 Too Many Requests` with `Retry-After` and `X-RateLimit-*` headers). When `API_AUTH_TOKEN` is set, all routes except `/health` require `Authorization: Bearer <token>`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns service status, Chroma chunk count, and Redis connectivity. |
| `POST` | `/ingest/text` | Chunks (`600`/`100`) and embeds inline text into ChromaDB, updates BM25, and invalidates cached answers. |
| `POST` | `/ingest/file` | Streams `.txt`, `.md`, or `.pdf` uploads (max 20 MB), extracts text, stores embeddings, updates BM25, and invalidates cached answers. |
| `POST` | `/retrieve` | Runs hybrid retrieval (`k=20` default) with optional NVIDIA reranking (`top_n=5`). |
| `POST` | `/query` | Runs guardrails, checks Redis cache, and queries `RAGAgent` (`MODEL_1` with `MODEL_2` fallback). |
| `POST` | `/evaluate` | Evaluates an answer's faithfulness and truthfulness (`0.0` to `1.0`). |
| `DELETE` | `/cache` | Invalidates a cached response by `query` and optional JSON `filter` query parameter. |

## Running tests

Run the full test suite (all tests use local stubs and require no live API keys or Redis, though `tests/test_logging.py` loads `.env` via `get_settings()`):

```powershell
.venv\Scripts\python.exe -m pytest -v
```
