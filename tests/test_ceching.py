import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from redis import RedisError

from src.agents.agent import AgentResponse
from src.api.ceching import RedisCache, build_redis_client


class FakeRedisClient:
    """In-memory Redis stub for unit testing RedisCache without a Redis server."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.last_ex: dict[str, int | None] = {}
        self.closed = False

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        self.last_ex[key] = ex
        return True

    def delete(self, *keys: str) -> int:
        count = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                count += 1
        return count

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True


def test_build_redis_client_from_settings_masks_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(redis_db="redis://default:super-secret@localhost:6379/0")

    with caplog.at_level(logging.INFO, logger="src.api.ceching"):
        with (
            patch("src.api.ceching.get_settings", return_value=fake_settings),
            patch("src.api.ceching.Redis.from_url") as mock_from_url,
        ):
            mock_from_url.return_value = FakeRedisClient()
            client = build_redis_client()
            assert client is mock_from_url.return_value
            mock_from_url.assert_called_once_with(
                "redis://default:super-secret@localhost:6379/0",
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=1.0,
            )

    assert "super-secret" not in caplog.text
    assert "redis://localhost:6379/0" in caplog.text


def test_build_redis_client_rejects_bad_urls(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.api.ceching"):
        with pytest.raises(ValueError, match="scheme"):
            build_redis_client("edis://localhost:6379")
        with pytest.raises(ValueError, match="hostname"):
            build_redis_client("redis://")
        with pytest.raises(ValueError, match="non-empty"):
            build_redis_client("   ")

    assert len(caplog.records) == 3


def test_cache_roundtrip_normalization_and_agent_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_redis = FakeRedisClient()

    with caplog.at_level(logging.INFO, logger="src.api.ceching"):
        with RedisCache(client=fake_redis) as cache:  # type: ignore[arg-type]
            assert cache.health_check() is True
            assert cache.default_ttl is None

            assert cache.set("k1", {"x": 1}) is True
            assert cache.get("k1") == {"x": 1}
            assert fake_redis.last_ex[f"{cache.prefix}:k1"] is None
            assert cache.delete("k1") == 1
            assert cache.get("k1") is None

            assert cache.set("k_exp", {"x": 2}, ttl=120) is True
            assert fake_redis.last_ex[f"{cache.prefix}:k_exp"] == 120

            # Query normalization + filter isolation
            assert cache.make_key("What  is  RAG?") == cache.make_key("what is rag?")
            assert cache.make_key("what is rag?", {"source": "a"}) != cache.make_key(
                "what is rag?", {"source": "b"}
            )

            original = AgentResponse(
                answer="Chunk size is 600.",
                documents=[Document(page_content="Chunk size 600.", metadata={"page": 1})],
            )
            assert cache.set_response("What is chunk size?", original) is True
            hit = cache.get_response("  what   is chunk size?  ")
            assert hit == original

    assert fake_redis.closed is True
    assert "Cached RAG response" in caplog.text
    assert "RAG cache hit" in caplog.text


def test_corrupt_cache_entries_are_evicted(caplog: pytest.LogCaptureFixture) -> None:
    fake_redis = FakeRedisClient()
    cache = RedisCache(client=fake_redis)  # type: ignore[arg-type]

    raw_key = f"{cache.prefix}:bad_json"
    fake_redis.store[raw_key] = "{not valid json"
    with caplog.at_level(logging.WARNING, logger="src.api.ceching"):
        assert cache.get("bad_json") is None
    assert raw_key not in fake_redis.store
    assert "Corrupt JSON" in caplog.text

    resp_key = cache.make_key("bad shape")
    fake_redis.store[resp_key] = '{"answer": 123}'
    assert cache.get_response("bad shape") is None
    assert resp_key not in fake_redis.store


def test_redis_error_fail_open_and_strict_modes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken = MagicMock()
    broken.get.side_effect = RedisError("connection refused")
    broken.set.side_effect = RedisError("connection refused")
    broken.delete.side_effect = RedisError("connection refused")
    broken.ping.side_effect = RedisError("connection refused")

    open_cache = RedisCache(client=broken, fail_open=True)
    with caplog.at_level(logging.ERROR, logger="src.api.ceching"):
        assert open_cache.get("k") is None
        assert open_cache.set("k", {"a": 1}) is False
        assert open_cache.delete("k") == 0
        assert open_cache.health_check() is False
    assert len(caplog.records) == 4

    strict_cache = RedisCache(client=broken, fail_open=False)
    with pytest.raises(RedisError):
        strict_cache.get("k")
    with pytest.raises(RedisError):
        strict_cache.set("k", {"a": 1})
    with pytest.raises(RedisError):
        strict_cache.delete("k")

    # memory_fallback=True uses in-memory cache + cooldown when Redis is unreachable
    fallback_cache = RedisCache(client=broken, fail_open=True, memory_fallback=True)
    broken.reset_mock()
    assert fallback_cache.set("k_mem", {"a": 42}) is True
    assert fallback_cache.get("k_mem") == {"a": 42}
    # Second get hits memory directly during cooldown without extra failing Redis calls
    assert fallback_cache.get("k_mem") == {"a": 42}
    assert broken.get.call_count == 0
    assert fallback_cache.delete("k_mem") == 1
    assert fallback_cache.get("k_mem") is None


def test_cache_validation_errors(caplog: pytest.LogCaptureFixture) -> None:
    fake_redis = FakeRedisClient()
    cache = RedisCache(client=fake_redis)  # type: ignore[arg-type]

    with caplog.at_level(logging.ERROR, logger="src.api.ceching"):
        with pytest.raises(ValueError):
            RedisCache(client=fake_redis, prefix="  ")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RedisCache(client=fake_redis, default_ttl=0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RedisCache(client=fake_redis, default_ttl=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RedisCache(client=object())  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cache.get("  ")
        with pytest.raises(TypeError):
            cache.set("bad_val", {1, 2, 3})
        with pytest.raises(TypeError):
            cache.set_response("q", "not-agent-response")  # type: ignore[arg-type]

    assert len(caplog.records) == 7


def test_cache_invalidate_all_empty_filter_and_bounded_memory() -> None:
    fake_redis = FakeRedisClient()
    cache = RedisCache(client=fake_redis)  # type: ignore[arg-type]

    assert cache.make_key("What is RAG?", {}) == cache.make_key("What is RAG?", None)

    resp = AgentResponse(answer="Chunk size is 600.", documents=[])
    assert cache.set_response("What is chunk size?", resp) is True
    assert cache.get_response("What is chunk size?") == resp

    cache.invalidate_all()
    assert cache.get_response("What is chunk size?") is None

    broken = MagicMock()
    broken.get.side_effect = RedisError("down")
    broken.set.side_effect = RedisError("down")
    broken.delete.side_effect = RedisError("down")
    bounded = RedisCache(
        client=broken,
        fail_open=True,
        memory_fallback=True,
        max_memory_items=2,
    )
    bounded.set("k1", {"v": 1})
    bounded.set("k2", {"v": 2})
    assert bounded.get("k1") == {"v": 1}  # k1 becomes most-recently-used
    bounded.set("k3", {"v": 3})  # evicts k2
    assert bounded.get("k2") is None
    assert bounded.get("k1") == {"v": 1}
    assert bounded.get("k3") == {"v": 3}
