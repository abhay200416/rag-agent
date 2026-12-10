import math
import re
import threading
from collections import Counter
from collections.abc import Iterable
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

from src.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"\w+")
DEFAULT_K = 20
DEFAULT_RRF_K = 60


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        logger.error("Invalid %s type: %s", name, type(value).__name__)
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        logger.error("Invalid %s value: %d", name, value)
        raise ValueError(f"{name} must be greater than 0")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        logger.error("Invalid %s type: %s", name, type(value).__name__)
        raise TypeError(f"{name} must be a float")
    as_float = float(value)
    below = min_value is not None and as_float < min_value
    above = max_value is not None and as_float > max_value
    if not math.isfinite(as_float) or below or above:
        logger.error("Invalid %s value: %r", name, value)
        if min_value is not None and max_value is not None:
            bound = f"[{min_value}, {max_value}]"
        elif min_value is not None:
            bound = f">= {min_value}"
        elif max_value is not None:
            bound = f"<= {max_value}"
        else:
            bound = "finite"
        raise ValueError(f"{name} must be a finite number ({bound})")
    return as_float


def _doc_identity(doc: Document) -> tuple[Any, Any, Any, str]:
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("chunk_index"),
        doc.page_content,
    )


_NUMERIC_OPS = {
    "$gt": lambda a, b: a > b,
    "$gte": lambda a, b: a >= b,
    "$lt": lambda a, b: a < b,
    "$lte": lambda a, b: a <= b,
}


def _validate_filter(filter_dict: dict[str, Any]) -> None:
    for key, expected in filter_dict.items():
        if key in ("$and", "$or"):
            if not isinstance(expected, list) or not expected:
                raise ValueError(f"Filter '{key}' must be a non-empty list of dicts")
            for sub in expected:
                if not isinstance(sub, dict):
                    raise ValueError(f"Filter '{key}' items must be dicts")
                _validate_filter(sub)
        elif key.startswith("$"):
            raise ValueError(f"Unsupported filter operator: {key}")
        elif isinstance(expected, dict):
            for op, operand in expected.items():
                if op not in ("$eq", "$ne", "$in", "$nin", *_NUMERIC_OPS):
                    raise ValueError(f"Unsupported filter operator: {op}")
                if op in ("$in", "$nin") and not isinstance(operand, (list, tuple, set)):
                    raise ValueError(f"Filter '{op}' requires a list of values")


def _matches_operator(actual: Any, op: str, operand: Any) -> bool:
    if op == "$eq":
        return actual == operand
    if op == "$ne":
        return actual != operand
    if op == "$in":
        return actual in operand
    if op == "$nin":
        return actual not in operand
    if op in _NUMERIC_OPS:
        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or isinstance(operand, bool)
            or not isinstance(operand, (int, float))
        ):
            return False
        return _NUMERIC_OPS[op](actual, operand)
    raise ValueError(f"Unsupported filter operator: {op}")


def _matches_filter(doc: Document, filter_dict: dict[str, Any]) -> bool:
    for key, expected in filter_dict.items():
        if key == "$and":
            if not all(_matches_filter(doc, sub) for sub in expected):
                return False
        elif key == "$or":
            if not any(_matches_filter(doc, sub) for sub in expected):
                return False
        elif isinstance(expected, dict):
            actual = doc.metadata.get(key)
            if not all(_matches_operator(actual, op, val) for op, val in expected.items()):
                return False
        elif doc.metadata.get(key) != expected:
            return False
    return True


class BM25Index:
    """In-memory Okapi BM25 lexical index over LangChain Documents."""

    def __init__(
        self,
        documents: Iterable[Document],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type for BM25: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        self.k1 = require_finite_float(k1, "k1", min_value=0.0)
        if self.k1 == 0.0:
            logger.error("Invalid k1 value: 0.0")
            raise ValueError("k1 must be greater than 0")
        self.b = require_finite_float(b, "b", min_value=0.0, max_value=1.0)

        self._documents: list[Document] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._total_len = 0
        self._seen_keys: set[tuple[Any, Any, Any, str]] = set()
        self._avgdl = 0.0
        self._idf: dict[str, float] = {}

        self.add_documents(documents)

        if not self._documents:
            logger.warning("Initialized empty BM25Index (0 indexed documents)")
        else:
            logger.debug(
                "Built BM25Index over %d documents (%d unique terms)",
                len(self._documents),
                len(self._df),
            )

    def add_documents(self, documents: Iterable[Document]) -> int:
        """Incrementally index new non-empty Documents without re-tokenizing existing ones."""
        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type for BM25: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        added = 0
        for idx, doc in enumerate(documents):
            if not isinstance(doc, Document):
                logger.error("Invalid item at documents[%d] for BM25: %s", idx, type(doc).__name__)
                raise TypeError(f"documents[{idx}] must be a Document")
            key = _doc_identity(doc)
            if key in self._seen_keys:
                continue
            tokens = _tokenize(doc.page_content)
            if not tokens:
                logger.warning("Skipping empty or non-tokenizable document at index %d in BM25", idx)
                continue
            freqs = Counter(tokens)
            self._seen_keys.add(key)
            self._documents.append(doc)
            self._doc_freqs.append(freqs)
            self._doc_lens.append(len(tokens))
            self._total_len += len(tokens)
            for term in freqs:
                self._df[term] += 1
            added += 1

        if added:
            n_docs = len(self._documents)
            self._avgdl = self._total_len / n_docs
            self._idf = {
                term: math.log((n_docs - term_df + 0.5) / (term_df + 0.5) + 1.0)
                for term, term_df in self._df.items()
            }
        return added

    def __len__(self) -> int:
        return len(self._documents)

    def score_documents(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return up to k (Document, bm25_score) pairs sorted descending by score."""
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid BM25 query: %r", query)
            raise ValueError("query must be a non-empty string")
        resolved_k = require_positive_int(k, "k")
        if filter is not None and not isinstance(filter, dict):
            logger.error("Invalid filter type: %s", type(filter).__name__)
            raise TypeError("filter must be a dict or None")
        if filter:
            _validate_filter(filter)

        if not self._documents or self._avgdl == 0.0:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            logger.warning("BM25 query produced no searchable tokens: %r", query)
            return []

        scored: list[tuple[Document, float]] = []
        for doc, freqs, dl in zip(self._documents, self._doc_freqs, self._doc_lens):
            if filter and not _matches_filter(doc, filter):
                continue

            score = 0.0
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            for term in query_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                term_idf = self._idf.get(term, 0.0)
                score += term_idf * (tf * (self.k1 + 1.0)) / (tf + denom_norm)

            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:resolved_k]

    def search(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Return up to k matching Documents sorted descending by BM25 score."""
        return [doc for doc, _ in self.score_documents(query=query, k=k, filter=filter)]


class HybridRetriever(BaseRetriever):
    """Combine dense ChromaDB vector search and BM25 lexical search via RRF."""

    vector_store: Any
    k: int = DEFAULT_K
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_k: int = DEFAULT_RRF_K
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    candidate_multiplier: int = 2

    _bm25: BM25Index | None = PrivateAttr(default=None)
    _lock: threading.RLock = PrivateAttr(default_factory=threading.RLock)

    def __init__(
        self,
        vector_store: Any,
        documents: Iterable[Document] | None = None,
        *,
        k: int = DEFAULT_K,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = DEFAULT_RRF_K,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        candidate_multiplier: int = 2,
    ) -> None:
        if vector_store is None or not callable(getattr(vector_store, "similarity_search", None)):
            logger.error("Invalid vector_store: must expose similarity_search()")
            raise TypeError("vector_store must provide a callable similarity_search method")

        validated_k = require_positive_int(k, "k")
        validated_dense_w = require_finite_float(dense_weight, "dense_weight", min_value=0.0)
        validated_bm25_w = require_finite_float(bm25_weight, "bm25_weight", min_value=0.0)
        if validated_dense_w + validated_bm25_w <= 0.0:
            logger.error("Invalid fusion weights: dense_weight + bm25_weight must be > 0")
            raise ValueError("At least one of dense_weight or bm25_weight must be > 0")

        validated_rrf_k = require_positive_int(rrf_k, "rrf_k")
        validated_mult = require_positive_int(candidate_multiplier, "candidate_multiplier")

        super().__init__(
            vector_store=vector_store,
            k=validated_k,
            dense_weight=validated_dense_w,
            bm25_weight=validated_bm25_w,
            rrf_k=validated_rrf_k,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            candidate_multiplier=validated_mult,
        )

        if self.bm25_weight > 0.0:
            self.refresh_bm25(documents)

    def refresh_bm25(self, documents: Iterable[Document] | None = None) -> int:
        """Rebuild the BM25 index from explicit documents or the vector store collection."""
        with self._lock:
            corpus: Iterable[Document]
            if documents is not None:
                corpus = documents
            elif callable(getattr(self.vector_store, "get_documents", None)):
                try:
                    corpus = self.vector_store.get_documents()
                except Exception as exc:
                    logger.error("Failed to load documents from vector_store for BM25: %s", exc)
                    raise
            else:
                logger.warning(
                    "No documents supplied and vector_store lacks get_documents(); BM25 index is empty"
                )
                corpus = ()

            self._bm25 = BM25Index(corpus, k1=self.bm25_k1, b=self.bm25_b)
            logger.info("Indexed %d documents in BM25 for HybridRetriever", len(self._bm25))
            return len(self._bm25)

    def index_documents(self, documents: Iterable[Document]) -> int:
        """Incrementally add newly ingested documents to the BM25 index."""
        if self.bm25_weight <= 0.0:
            return 0
        with self._lock:
            if self._bm25 is None:
                return self.refresh_bm25(documents)
            added = self._bm25.add_documents(documents)
            logger.info(
                "Incrementally indexed %d documents in BM25 (total=%d)",
                added,
                len(self._bm25),
            )
            return len(self._bm25)

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Run dense + BM25 search and fuse rankings with weighted Reciprocal Rank Fusion."""
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid retrieval query: %r", query)
            raise ValueError("query must be a non-empty string")
        resolved_k = self.k if k is None else require_positive_int(k, "k")
        if filter is not None and not isinstance(filter, dict):
            logger.error("Invalid filter type: %s", type(filter).__name__)
            raise TypeError("filter must be a dict or None")
        if filter:
            _validate_filter(filter)

        candidate_k = resolved_k * self.candidate_multiplier
        dense_docs = self._run_dense(query, candidate_k, filter) if self.dense_weight > 0.0 else []
        bm25_docs = (
            self._run_bm25(query, candidate_k, filter)
            if self.bm25_weight > 0.0 and self._bm25 is not None
            else []
        )

        fused = self._fuse_rrf(dense_docs, bm25_docs)[:resolved_k]
        logger.info(
            "Hybrid search returned %d documents (k=%d, dense=%d, bm25=%d)",
            len(fused),
            resolved_k,
            len(dense_docs),
            len(bm25_docs),
        )
        return fused

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        return self.retrieve(query)

    def _run_dense(
        self,
        query: str,
        candidate_k: int,
        filter: dict[str, Any] | None,
    ) -> list[Document]:
        fetch_k = candidate_k
        if callable(getattr(self.vector_store, "count", None)):
            try:
                total = int(self.vector_store.count())
            except Exception as exc:
                logger.error("Failed to check vector_store count before dense search: %s", exc)
                raise
            if total == 0:
                logger.warning("Vector store collection is empty; skipping dense search")
                return []
            fetch_k = min(candidate_k, total)

        try:
            return list(self.vector_store.similarity_search(query=query, k=fetch_k, filter=filter))
        except Exception as exc:
            logger.error("Dense similarity search failed: %s", exc)
            raise

    def _run_bm25(
        self,
        query: str,
        candidate_k: int,
        filter: dict[str, Any] | None,
    ) -> list[Document]:
        with self._lock:
            assert self._bm25 is not None
            try:
                return self._bm25.search(query=query, k=candidate_k, filter=filter)
            except Exception as exc:
                logger.error("BM25 lexical search failed: %s", exc)
                raise

    def _fuse_rrf(
        self,
        dense_docs: list[Document],
        bm25_docs: list[Document],
    ) -> list[Document]:
        scores: dict[tuple[Any, Any, Any, str], float] = {}
        docs_by_key: dict[tuple[Any, Any, Any, str], Document] = {}

        for weight, ranked_docs in (
            (self.dense_weight, dense_docs),
            (self.bm25_weight, bm25_docs),
        ):
            if weight <= 0.0:
                continue
            for rank, doc in enumerate(ranked_docs, start=1):
                key = _doc_identity(doc)
                if key not in docs_by_key:
                    docs_by_key[key] = doc
                scores[key] = scores.get(key, 0.0) + weight / (self.rrf_k + rank)

        ranked_keys = sorted(scores, key=lambda item: scores[item], reverse=True)
        return [docs_by_key[key] for key in ranked_keys]
