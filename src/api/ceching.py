import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import urlparse

from langchain_core.documents import Document
from redis import Redis, RedisError

from src.agents.agent import AgentResponse
from src.config import get_settings
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_PREFIX = "agent_alpha:rag"
DEFAULT_RETRY_COOLDOWN_SECONDS = 30.0
DEFAULT_MAX_MEMORY_ITEMS = 1000
_VALID_REDIS_SCHEMES = ("redis", "rediss", "unix")


def _mask_redis_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme.lower() == "unix":
        return f"unix://{parsed.path}"
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme.lower()}://{host}{port}{parsed.path}"


def _validate_redis_url(url: object) -> str:
    if not isinstance(url, str) or not url.strip():
        logger.error("Invalid Redis URL: empty value")
        raise ValueError("redis_db URL must be a non-empty string")
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _VALID_REDIS_SCHEMES:
        logger.error("Invalid Redis URL scheme: %r", scheme)
        raise ValueError(
            f"Invalid Redis URL scheme '{scheme}' (expected redis://, rediss://, or unix://)"
        )
    if scheme != "unix" and not parsed.hostname:
        logger.error("Invalid Redis URL (missing hostname): %s", _mask_redis_url(cleaned))
        raise ValueError("Redis URL must include a hostname")
    return cleaned


def _validate_optional_ttl(ttl: object) -> int | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, int):
        logger.error("Invalid TTL type: %s", type(ttl).__name__)
        raise TypeError("ttl must be an int or None")
    if ttl <= 0:
        logger.error("Invalid TTL value: %d", ttl)
        raise ValueError("ttl must be greater than 0")
    return ttl


def build_redis_client(
    url: str | None = None,
    *,
    decode_responses: bool = True,
    socket_connect_timeout: float = 0.5,
    socket_timeout: float = 1.0,
) -> Redis:
    """Create a Redis client from .env settings (`redis_db`) or an explicit URL."""
    if url is not None:
        raw_url = url
    else:
        try:
            raw_url = get_settings().redis_db
        except Exception as exc:
            logger.error("Failed to load application settings for Redis: %s", exc)
            raise

    resolved_url = _validate_redis_url(raw_url)
    safe_target = _mask_redis_url(resolved_url)

    try:
        client = Redis.from_url(
            resolved_url,
            decode_responses=decode_responses,
            socket_connect_timeout=socket_connect_timeout,
            socket_timeout=socket_timeout,
        )
    except Exception as exc:
        logger.error("Failed to initialize Redis client for %s: %s", safe_target, exc)
        raise

    logger.info("Initialized Redis client (target=%s)", safe_target)
    return client


class RedisCache:
    """Redis-backed JSON and RAG response cache (persistent by default, optional TTL)."""

    def __init__(
        self,
        client: Redis | None = None,
        *,
        prefix: str = DEFAULT_CACHE_PREFIX,
        default_ttl: int | None = None,
        fail_open: bool = True,
        memory_fallback: bool = False,
        retry_cooldown_seconds: float = DEFAULT_RETRY_COOLDOWN_SECONDS,
        max_memory_items: int = DEFAULT_MAX_MEMORY_ITEMS,
    ) -> None:
        if not isinstance(prefix, str) or not prefix.strip():
            logger.error("Invalid cache prefix: %r", prefix)
            raise ValueError("prefix must be a non-empty string")
        if not isinstance(fail_open, bool):
            logger.error("Invalid fail_open type: %s", type(fail_open).__name__)
            raise TypeError("fail_open must be a bool")
        if not isinstance(memory_fallback, bool):
            logger.error("Invalid memory_fallback type: %s", type(memory_fallback).__name__)
            raise TypeError("memory_fallback must be a bool")
        if isinstance(max_memory_items, bool) or not isinstance(max_memory_items, int) or max_memory_items <= 0:
            raise ValueError("max_memory_items must be a positive integer")

        validated_ttl = _validate_optional_ttl(default_ttl)
        if client is not None and not all(
            callable(getattr(client, method, None)) for method in ("get", "set", "delete")
        ):
            logger.error("Invalid Redis client: missing get/set/delete methods")
            raise TypeError("client must provide callable get(), set(), and delete() methods")

        self.client = client if client is not None else build_redis_client()
        self.prefix = prefix.strip().rstrip(":")
        self.default_ttl = validated_ttl
        self.fail_open = fail_open
        self.memory_fallback = memory_fallback
        self.retry_cooldown_seconds = float(retry_cooldown_seconds)
        self.max_memory_items = max_memory_items
        self._memory_store: OrderedDict[str, tuple[str, float | None]] = OrderedDict()
        self._memory_lock = threading.Lock()
        self._redis_retry_at = 0.0
        self._version_key = f"{self.prefix}:__version__"
        self._local_version = 0

    def _current_version(self) -> int:
        if self._redis_available():
            try:
                raw = self.client.get(self._version_key)
                if isinstance(raw, (bytes, bytearray)):
                    raw = raw.decode("utf-8", errors="ignore")
                if isinstance(raw, (str, int)):
                    ver = int(raw)
                    self._local_version = max(self._local_version, ver)
                    return self._local_version
            except (RedisError, ValueError):
                pass
        return self._local_version

    def invalidate_all(self) -> int:
        """Bump the cache namespace version so previously cached RAG responses are bypassed."""
        next_ver = max(self._current_version(), self._local_version) + 1
        self._local_version = next_ver
        with self._memory_lock:
            self._memory_store.clear()
        if self._redis_available():
            try:
                self.client.set(self._version_key, str(next_ver))
            except RedisError as exc:
                logger.warning("Failed to persist cache version bump to Redis: %s", exc)
                if not self.fail_open:
                    raise
                self._trip_cooldown()
        logger.info("Invalidated RAG cache namespace (version=%d)", next_ver)
        return next_ver

    def make_key(self, query: str, filter: dict[str, Any] | None = None) -> str:
        """Build a deterministic Redis key for a normalized RAG query and optional filter."""
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid cache query: %r", query)
            raise ValueError("query must be a non-empty string")
        if filter is not None and not isinstance(filter, dict):
            logger.error("Invalid cache filter type: %s", type(filter).__name__)
            raise TypeError("filter must be a dict or None")

        normalized_query = " ".join(query.strip().lower().split())
        resolved_filter = filter if filter else None
        payload = json.dumps(
            {
                "v": self._current_version(),
                "query": normalized_query,
                "filter": resolved_filter,
            },
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"{self.prefix}:{digest}"

    def get(self, key: str) -> Any | None:
        """Fetch and JSON-decode a cached entry, returning None on miss or corrupt data."""
        namespaced = self._namespace_key(key)
        raw: Any = None
        if self._redis_available():
            try:
                raw = self.client.get(namespaced)
            except RedisError as exc:
                logger.error("Redis GET failed for key '%s': %s", namespaced, exc)
                if not self.fail_open:
                    raise
                self._trip_cooldown()
                raw = self._memory_get(namespaced) if self.memory_fallback else None
        elif self.memory_fallback:
            raw = self._memory_get(namespaced)

        if raw is None:
            logger.debug("Cache miss for key '%s'", namespaced)
            return None

        raw_str = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        try:
            value = json.loads(raw_str)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupt JSON in cache key '%s' (%s); evicting entry", namespaced, exc)
            self.delete(namespaced)
            return None

        logger.debug("Cache hit for key '%s'", namespaced)
        return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> bool:
        """JSON-encode and store a value in Redis with optional TTL (seconds)."""
        namespaced = self._namespace_key(key)
        resolved_ttl = self.default_ttl if ttl is None else _validate_optional_ttl(ttl)
        try:
            serialized = json.dumps(value)
        except (TypeError, ValueError) as exc:
            logger.error("Failed to JSON-serialize cache value for key '%s': %s", namespaced, exc)
            raise TypeError("Cached value must be JSON-serializable") from exc

        if self._redis_available():
            try:
                if resolved_ttl is not None:
                    self.client.set(namespaced, serialized, ex=resolved_ttl)
                else:
                    self.client.set(namespaced, serialized)
                logger.debug("Cached value for key '%s' (ttl=%s)", namespaced, resolved_ttl)
                return True
            except RedisError as exc:
                logger.error("Redis SET failed for key '%s': %s", namespaced, exc)
                if not self.fail_open:
                    raise
                self._trip_cooldown()

        if self.memory_fallback:
            self._memory_set(namespaced, serialized, resolved_ttl)
            return True
        return False

    def delete(self, key: str) -> int:
        """Delete a cached entry by key and return number of deleted keys."""
        namespaced = self._namespace_key(key)
        mem_deleted = self._memory_delete(namespaced) if self.memory_fallback else 0
        if self._redis_available():
            try:
                deleted = int(self.client.delete(namespaced))
                logger.debug("Deleted %d cache key(s) for '%s'", deleted, namespaced)
                return deleted or mem_deleted
            except RedisError as exc:
                logger.error("Redis DELETE failed for key '%s': %s", namespaced, exc)
                if not self.fail_open:
                    raise
                self._trip_cooldown()
        return mem_deleted

    def get_response(
        self,
        query: str,
        filter: dict[str, Any] | None = None,
    ) -> AgentResponse | None:
        """Fetch a cached AgentResponse for a RAG query and optional filter."""
        key = self.make_key(query, filter)
        cached = self.get(key)
        if cached is None:
            return None
        if not isinstance(cached, dict) or not isinstance(cached.get("answer"), str):
            logger.warning("Invalid cached AgentResponse shape for key '%s'; evicting", key)
            self.delete(key)
            return None

        raw_docs = cached.get("documents", [])
        if not isinstance(raw_docs, list):
            logger.warning("Invalid cached documents list for key '%s'; evicting", key)
            self.delete(key)
            return None

        docs: list[Document] = []
        for item in raw_docs:
            if not isinstance(item, dict) or not isinstance(item.get("page_content"), str):
                logger.warning("Corrupt document entry in cached key '%s'; evicting", key)
                self.delete(key)
                return None
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            docs.append(Document(page_content=item["page_content"], metadata=meta))

        logger.info("RAG cache hit for query (documents=%d)", len(docs))
        return AgentResponse(answer=cached["answer"], documents=docs)

    def set_response(
        self,
        query: str,
        response: AgentResponse,
        filter: dict[str, Any] | None = None,
        ttl: int | None = None,
    ) -> bool:
        """Store an AgentResponse in Redis under the query's deterministic key."""
        if not isinstance(response, AgentResponse):
            logger.error("Invalid response type for cache: %s", type(response).__name__)
            raise TypeError("response must be an AgentResponse")

        key = self.make_key(query, filter)
        payload = {
            "answer": response.answer,
            "documents": [
                {"page_content": doc.page_content, "metadata": dict(doc.metadata)}
                for doc in response.documents
            ],
        }
        stored = self.set(key, payload, ttl=ttl)
        if stored:
            logger.info("Cached RAG response (documents=%d)", len(response.documents))
        return stored

    def health_check(self) -> bool:
        """Ping Redis and return True when reachable, False otherwise."""
        ping_fn = getattr(self.client, "ping", None)
        if not callable(ping_fn):
            logger.error("Redis client does not expose ping()")
            return False
        try:
            ok = bool(ping_fn())
            if ok:
                self._redis_retry_at = 0.0
            return ok
        except RedisError as exc:
            logger.error("Redis health check failed: %s", exc)
            self._trip_cooldown()
            return False

    def _redis_available(self) -> bool:
        return not self.memory_fallback or time.monotonic() >= self._redis_retry_at

    def _trip_cooldown(self) -> None:
        if self.memory_fallback and self.retry_cooldown_seconds > 0:
            self._redis_retry_at = time.monotonic() + self.retry_cooldown_seconds

    def _memory_get(self, key: str) -> str | None:
        with self._memory_lock:
            entry = self._memory_store.get(key)
            if entry is None:
                return None
            val, expires_at = entry
            if expires_at is not None and time.monotonic() >= expires_at:
                del self._memory_store[key]
                return None
            self._memory_store.move_to_end(key)
            return val

    def _memory_set(self, key: str, value: str, ttl: int | None) -> None:
        expires_at = (time.monotonic() + ttl) if ttl is not None else None
        with self._memory_lock:
            self._memory_store[key] = (value, expires_at)
            self._memory_store.move_to_end(key)
            while len(self._memory_store) > self.max_memory_items:
                self._memory_store.popitem(last=False)

    def _memory_delete(self, key: str) -> int:
        with self._memory_lock:
            return 1 if self._memory_store.pop(key, None) is not None else 0

    def close(self) -> None:
        """Close the underlying Redis client connection pool."""
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
                logger.debug("Closed Redis client")
            except Exception as exc:
                logger.warning("Error closing Redis client: %s", exc)

    def __enter__(self) -> "RedisCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _namespace_key(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            logger.error("Invalid cache key: %r", key)
            raise ValueError("key must be a non-empty string")
        cleaned = key.strip()
        prefix_marker = f"{self.prefix}:"
        return cleaned if cleaned.startswith(prefix_marker) else f"{prefix_marker}{cleaned}"
