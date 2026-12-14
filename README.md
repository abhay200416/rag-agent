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

```text
src/
├── agents/
│   ├── __init__.py
│   └── agent.py              # RAG agent & LLM fallback
├── api/
│   ├── app.py                # FastAPI endpoints & rate limiter
│   └── ceching.py            # Redis & fallback cache
├── data_ingestion/
│   ├── _validation.py        # File & path validation
│   ├── chunking.py           # Text chunking
│   ├── embedding.py          # Embeddings & ChromaDB store
│   ├── pdf.py                # PDF loader
│   └── text.py               # Text/Markdown loader
├── frontend/
│   └── streamlit.py          # Streamlit UI
├── retrieval/
│   ├── reranking.py          # NVIDIA document reranker
│   └── retrieval.py          # BM25 + Chroma hybrid search
├── config.py                 # Env settings
├── eval.py                   # Answer evaluation
├── guardrails.py             # Input/output guardrails
└── logging.py                # Logging setup
tests/                        # Unit & integration tests
```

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
