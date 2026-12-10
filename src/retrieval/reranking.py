import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_nvidia_ai_endpoints import NVIDIARerank

from src.config import get_settings
from src.logging import get_logger
from src.retrieval.retrieval import require_finite_float, require_positive_int

logger = get_logger(__name__)

DEFAULT_RERANK_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"
DEFAULT_TOP_N = 5
TruncateMode = Literal["NONE", "END"]
_TOKEN_RE = re.compile(r"\w+")


class LexicalReranker(BaseDocumentCompressor):
    """Local lexical/phrase fallback reranker used when hosted rerank APIs are unavailable."""

    top_n: int = DEFAULT_TOP_N

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        if not documents or self.top_n < 1:
            return []

        query_lower = query.strip().lower()
        query_terms = _TOKEN_RE.findall(query_lower)
        unique_terms = set(query_terms)

        scored: list[tuple[Document, float]] = []
        total = max(len(documents), 1)
        for idx, doc in enumerate(documents):
            content_lower = doc.page_content.lower()
            doc_tokens = _TOKEN_RE.findall(content_lower)
            if not unique_terms or not doc_tokens:
                score = (total - idx) / (total * 100.0)
            else:
                counts = Counter(doc_tokens)
                matched = sum(1 for term in unique_terms if counts[term] > 0)
                coverage = matched / len(unique_terms)
                tf_bonus = sum(min(counts[term], 3) for term in unique_terms) / (
                    len(unique_terms) * 3.0
                )
                phrase_bonus = 0.25 if len(query_lower) > 3 and query_lower in content_lower else 0.0
                rank_tiebreak = (total - idx) / (total * 1000.0)
                score = coverage * 0.7 + tf_bonus * 0.3 + phrase_bonus + rank_tiebreak
            scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            doc.model_copy(update={"metadata": {**doc.metadata, "relevance_score": score}})
            for doc, score in scored[: self.top_n]
        ]


def build_reranker(
    model: str | None = None,
    api_key: str | None = None,
    top_n: int = DEFAULT_TOP_N,
    truncate: TruncateMode = "END",
) -> NVIDIARerank:
    """Create the configured NVIDIARerank document compressor."""
    validated_top_n = require_positive_int(top_n, "top_n")
    if truncate not in ("NONE", "END"):
        logger.error("Invalid truncate mode: %r", truncate)
        raise ValueError("truncate must be 'NONE' or 'END'")

    resolved_model = DEFAULT_RERANK_MODEL if model is None else model
    if not isinstance(resolved_model, str) or not resolved_model.strip():
        logger.error("Invalid rerank model name: %r", resolved_model)
        raise ValueError("rerank model must be a non-empty string")
    resolved_model = resolved_model.strip()

    if api_key is not None:
        resolved_key = api_key
    else:
        try:
            resolved_key = get_settings().nvidia_api_key.get_secret_value()
        except Exception as exc:
            logger.error("Failed to load application settings for reranker: %s", exc)
            raise

    if not isinstance(resolved_key, str) or not resolved_key.strip():
        logger.error("Missing NVIDIA API key for rerank model '%s'", resolved_model)
        raise ValueError(f"NVIDIA API key is required for rerank model '{resolved_model}'")

    try:
        reranker = NVIDIARerank(
            model=resolved_model,
            api_key=resolved_key,
            top_n=validated_top_n,
            truncate=truncate,
        )
    except Exception as exc:
        logger.error("Failed to initialize NVIDIARerank for '%s': %s", resolved_model, exc)
        raise

    logger.info(
        "Initialized NVIDIARerank client (model=%s, top_n=%d)",
        resolved_model,
        validated_top_n,
    )
    return reranker


class DocumentReranker(BaseDocumentCompressor):
    """Rerank retrieved RAG Documents using NVIDIA NIM with optional local fallback."""

    compressor: BaseDocumentCompressor
    fallback_compressor: BaseDocumentCompressor | None = None
    top_n: int = DEFAULT_TOP_N
    min_score: float | None = None

    def __init__(
        self,
        compressor: BaseDocumentCompressor | None = None,
        *,
        fallback_compressor: BaseDocumentCompressor | None = None,
        top_n: int = DEFAULT_TOP_N,
        min_score: float | None = None,
    ) -> None:
        validated_top_n = require_positive_int(top_n, "top_n")
        validated_min_score = (
            None if min_score is None else require_finite_float(min_score, "min_score")
        )

        if compressor is not None and not isinstance(compressor, BaseDocumentCompressor):
            logger.error("Invalid compressor type: %s", type(compressor).__name__)
            raise TypeError("compressor must be a BaseDocumentCompressor instance or None")
        if fallback_compressor is not None and not isinstance(
            fallback_compressor, BaseDocumentCompressor
        ):
            logger.error(
                "Invalid fallback_compressor type: %s", type(fallback_compressor).__name__
            )
            raise TypeError("fallback_compressor must be a BaseDocumentCompressor instance or None")

        resolved_compressor = (
            compressor if compressor is not None else build_reranker(top_n=validated_top_n)
        )
        resolved_fallback = (
            fallback_compressor
            if fallback_compressor is not None
            else (LexicalReranker(top_n=validated_top_n) if compressor is None else None)
        )
        super().__init__(
            compressor=resolved_compressor,
            fallback_compressor=resolved_fallback,
            top_n=validated_top_n,
            min_score=validated_min_score,
        )

    def rerank(
        self,
        query: str,
        documents: Iterable[Document],
        top_n: int | None = None,
        callbacks: Callbacks | None = None,
    ) -> list[Document]:
        """Validate inputs, rerank non-empty documents, and return top results."""
        resolved_top_n, clean_docs = self._prepare_inputs(query, documents, top_n)
        if not clean_docs:
            return []

        active_compressor = self._compressor_with_top_n(self.compressor, resolved_top_n)
        try:
            ranked = list(
                active_compressor.compress_documents(
                    documents=clean_docs,
                    query=query,
                    callbacks=callbacks,
                )
            )
        except Exception as exc:
            fb = self._fallback_on_error(exc, len(clean_docs), resolved_top_n, is_async=False)
            ranked = list(fb.compress_documents(documents=clean_docs, query=query, callbacks=callbacks))

        return self._finalize_results(ranked, len(clean_docs), resolved_top_n)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> list[Document]:
        """Compress retrieved documents for LangChain BaseDocumentCompressor compatibility."""
        return self.rerank(query=query, documents=documents, callbacks=callbacks)

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> list[Document]:
        """Asynchronously rerank retrieved documents."""
        resolved_top_n, clean_docs = self._prepare_inputs(query, documents, None)
        if not clean_docs:
            return []

        active_compressor = self._compressor_with_top_n(self.compressor, resolved_top_n)
        try:
            ranked = list(
                await active_compressor.acompress_documents(
                    documents=clean_docs,
                    query=query,
                    callbacks=callbacks,
                )
            )
        except Exception as exc:
            fb = self._fallback_on_error(exc, len(clean_docs), resolved_top_n, is_async=True)
            ranked = list(
                await fb.acompress_documents(documents=clean_docs, query=query, callbacks=callbacks)
            )

        return self._finalize_results(ranked, len(clean_docs), resolved_top_n)

    def _fallback_on_error(
        self,
        exc: Exception,
        doc_count: int,
        resolved_top_n: int,
        *,
        is_async: bool,
    ) -> BaseDocumentCompressor:
        if self.fallback_compressor is None:
            prefix = "Async reranking" if is_async else "Reranking"
            logger.error("%s failed for %d documents: %s", prefix, doc_count, exc)
            raise exc
        logger.warning(
            "%s failed (%s); using %s fallback",
            "Async primary reranker" if is_async else "Primary reranker",
            exc,
            type(self.fallback_compressor).__name__,
        )
        if "[410]" in str(exc):
            # Avoid repeating HTTP round-trips against a permanently EOL endpoint.
            self.compressor = self.fallback_compressor
        return self._compressor_with_top_n(self.fallback_compressor, resolved_top_n)

    def _prepare_inputs(
        self,
        query: str,
        documents: Iterable[Document],
        top_n: int | None,
    ) -> tuple[int, list[Document]]:
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid rerank query: %r", query)
            raise ValueError("query must be a non-empty string")

        resolved_top_n = (
            self.top_n if top_n is None else require_positive_int(top_n, "top_n")
        )

        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        clean_docs: list[Document] = []
        total_count = 0
        for idx, doc in enumerate(documents):
            total_count += 1
            if not isinstance(doc, Document):
                logger.error("Invalid item at documents[%d]: %s", idx, type(doc).__name__)
                raise TypeError(f"documents[{idx}] must be a Document")
            if not doc.page_content.strip():
                source = doc.metadata.get("source", f"index={idx}")
                logger.warning("Skipping empty document at index %d (%s) before reranking", idx, source)
                continue
            clean_docs.append(doc)

        if total_count == 0 or not clean_docs:
            logger.warning("No non-empty documents provided for reranking")
            return resolved_top_n, []

        return resolved_top_n, clean_docs

    @staticmethod
    def _compressor_with_top_n(
        compressor: BaseDocumentCompressor, resolved_top_n: int
    ) -> BaseDocumentCompressor:
        current_top_n = getattr(compressor, "top_n", None)
        if current_top_n is not None and current_top_n != resolved_top_n:
            return compressor.model_copy(update={"top_n": resolved_top_n})
        return compressor

    def _finalize_results(
        self,
        ranked: list[Document],
        input_count: int,
        resolved_top_n: int,
    ) -> list[Document]:
        results = ranked
        if self.min_score is not None:
            filtered: list[Document] = []
            for doc in ranked:
                score = doc.metadata.get("relevance_score")
                if (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and math.isfinite(float(score))
                    and float(score) >= self.min_score
                ):
                    filtered.append(doc)
            results = filtered

        results = results[:resolved_top_n]
        logger.info(
            "Reranked %d documents to %d results (top_n=%d)",
            input_count,
            len(results),
            resolved_top_n,
        )
        return results
