import asyncio
import math
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from src.config import get_settings
from src.guardrails import Guardrails
from src.logging import get_logger
from src.retrieval.reranking import DocumentReranker
from src.retrieval.retrieval import HybridRetriever

logger = get_logger(__name__)

FALLBACK_ANSWER = "I don't know."

DEFAULT_SYSTEM_PROMPT = (
    "You are a grounded RAG question-answering assistant. "
    "Answer the user's question using ONLY the provided context passages. "
    "Do not use prior knowledge, assumptions, or external facts. "
    "If the provided context does not contain enough information to answer the question, "
    f'respond with exactly: "{FALLBACK_ANSWER}"'
)


@dataclass(frozen=True)
class AgentResponse:
    """Final answer paired with the reranked Documents used to ground it."""

    answer: str
    documents: list[Document]

    def __str__(self) -> str:
        return self.answer


def _resolve_model_config(
    model: str | None,
    api_key: str | None,
    temperature: float,
    *,
    model_attr: str,
    key_attr: str,
    provider_label: str,
) -> tuple[str, str, float]:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        logger.error("Invalid temperature type: %s", type(temperature).__name__)
        raise TypeError("temperature must be a float")
    temp_val = float(temperature)
    if not math.isfinite(temp_val) or temp_val < 0.0 or temp_val > 2.0:
        logger.error("Invalid temperature value: %r", temperature)
        raise ValueError("temperature must be a finite number in [0.0, 2.0]")

    settings = None
    if model is None or api_key is None:
        try:
            settings = get_settings()
        except Exception as exc:
            logger.error("Failed to load application settings for %s model: %s", provider_label, exc)
            raise

    resolved_model = model if model is not None else getattr(settings, model_attr)
    if not isinstance(resolved_model, str) or not resolved_model.strip():
        logger.error("Invalid %s model name: %r", provider_label, resolved_model)
        raise ValueError(f"{provider_label} model must be a non-empty string")

    resolved_key = (
        api_key if api_key is not None else getattr(settings, key_attr).get_secret_value()
    )
    if not isinstance(resolved_key, str) or not resolved_key.strip():
        logger.error("Missing API key for %s model '%s'", provider_label, resolved_model.strip())
        raise ValueError(f"API key is required for {provider_label} model '{resolved_model.strip()}'")

    return resolved_model.strip(), resolved_key, temp_val


def build_chat_model(
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """Create the primary Google Gemini chat model (MODEL_1) for RAG synthesis."""
    resolved_model, resolved_key, temp_val = _resolve_model_config(
        model,
        api_key,
        temperature,
        model_attr="model_1",
        key_attr="google_api_key",
        provider_label="Google chat",
    )
    try:
        chat_model = ChatGoogleGenerativeAI(
            model=resolved_model,
            api_key=resolved_key,
            temperature=temp_val,
        )
    except Exception as exc:
        logger.error("Failed to initialize ChatGoogleGenerativeAI '%s': %s", resolved_model, exc)
        raise

    logger.info("Initialized ChatGoogleGenerativeAI (model=%s, temperature=%s)", resolved_model, temp_val)
    return chat_model


def build_fallback_chat_model(
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatNVIDIA:
    """Create the fallback NVIDIA chat model (MODEL_2) for RAG synthesis."""
    resolved_model, resolved_key, temp_val = _resolve_model_config(
        model,
        api_key,
        temperature,
        model_attr="model_2",
        key_attr="nvidia_api_key",
        provider_label="NVIDIA fallback chat",
    )
    try:
        chat_model = ChatNVIDIA(
            model=resolved_model,
            api_key=resolved_key,
            temperature=temp_val,
        )
    except Exception as exc:
        logger.error("Failed to initialize ChatNVIDIA '%s': %s", resolved_model, exc)
        raise

    logger.info("Initialized ChatNVIDIA fallback (model=%s, temperature=%s)", resolved_model, temp_val)
    return chat_model


def build_langfuse_client(
    public_key: str | None = None,
    secret_key: str | None = None,
    base_url: str | None = None,
    *,
    tracing_enabled: bool = True,
) -> Langfuse:
    """Create a Langfuse observability client from .env settings or explicit credentials."""
    if public_key is None or secret_key is None or base_url is None:
        try:
            settings = get_settings()
        except Exception as exc:
            logger.error("Failed to load application settings for Langfuse: %s", exc)
            raise
        resolved_public = public_key if public_key is not None else settings.langfuse_public_key
        resolved_secret = (
            secret_key if secret_key is not None else settings.langfuse_secret_key.get_secret_value()
        )
        resolved_url = base_url if base_url is not None else str(settings.langfuse_base_url)
    else:
        resolved_public = public_key
        resolved_secret = secret_key
        resolved_url = base_url

    if not isinstance(resolved_public, str) or not resolved_public.strip():
        logger.error("Missing Langfuse public key")
        raise ValueError("langfuse_public_key must be a non-empty string")
    if not isinstance(resolved_secret, str) or not resolved_secret.strip():
        logger.error("Missing Langfuse secret key")
        raise ValueError("langfuse_secret_key must be a non-empty string")
    if not isinstance(resolved_url, str) or not resolved_url.strip().rstrip("/"):
        logger.error("Missing Langfuse base URL")
        raise ValueError("langfuse_base_url must be a non-empty string")
    clean_url = resolved_url.strip().rstrip("/")

    try:
        client = Langfuse(
            public_key=resolved_public.strip(),
            secret_key=resolved_secret.strip(),
            base_url=clean_url,
            tracing_enabled=tracing_enabled,
        )
    except Exception as exc:
        logger.error("Failed to initialize Langfuse client: %s", exc)
        raise

    logger.info("Initialized Langfuse observability client (base_url=%s)", clean_url)
    return client


class RAGAgent:
    """Generate grounded answers from final reranked retrievals, or 'I don't know.'."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker: DocumentReranker | None = None,
        model: BaseChatModel | None = None,
        fallback_model: BaseChatModel | None = None,
        guardrails: Guardrails | None = None,
        langfuse_client: Langfuse | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if retriever is not None and not callable(getattr(retriever, "retrieve", None)):
            logger.error("Invalid retriever: must expose retrieve()")
            raise TypeError("retriever must provide a callable retrieve() method or be None")
        if reranker is not None and not callable(getattr(reranker, "rerank", None)):
            logger.error("Invalid reranker: must expose rerank()")
            raise TypeError("reranker must provide a callable rerank() method or be None")
        if model is not None and not isinstance(model, BaseChatModel):
            logger.error("Invalid model type: %s", type(model).__name__)
            raise TypeError("model must be a BaseChatModel instance or None")
        if fallback_model is not None and not isinstance(fallback_model, BaseChatModel):
            logger.error("Invalid fallback_model type: %s", type(fallback_model).__name__)
            raise TypeError("fallback_model must be a BaseChatModel instance or None")
        if guardrails is not None and not isinstance(guardrails, Guardrails):
            logger.error("Invalid guardrails type: %s", type(guardrails).__name__)
            raise TypeError("guardrails must be a Guardrails instance or None")
        if langfuse_client is not None and not isinstance(langfuse_client, Langfuse):
            logger.error("Invalid langfuse_client type: %s", type(langfuse_client).__name__)
            raise TypeError("langfuse_client must be a Langfuse instance or None")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            logger.error("Invalid system_prompt: %r", system_prompt)
            raise ValueError("system_prompt must be a non-empty string")

        self.retriever = retriever
        self.reranker = reranker
        self.guardrails = guardrails if guardrails is not None else Guardrails()
        self.model = model if model is not None else build_chat_model()
        self.fallback_model = (
            fallback_model
            if fallback_model is not None
            else (build_fallback_chat_model() if model is None else None)
        )
        self.langfuse = (
            langfuse_client
            if langfuse_client is not None
            else (build_langfuse_client() if model is None else None)
        )
        resources = getattr(self.langfuse, "_resources", None) if self.langfuse is not None else None
        self._langfuse_public_key: str | None = getattr(resources, "public_key", None)

        self.system_prompt = system_prompt.strip()
        logger.info(
            "Initialized RAGAgent (fallback_enabled=%s, langfuse_enabled=%s)",
            self.fallback_model is not None,
            self.langfuse is not None,
        )

    def answer(
        self,
        query: str,
        *,
        filter: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Run guardrails -> hybrid retrieval -> reranking -> grounded answer generation."""
        self._validate_pipeline_inputs(query, filter)
        assert self.retriever is not None and self.reranker is not None

        try:
            with self._observe("rag-agent", "agent", {"query": query, "filter": filter}) as root:
                blocked = self._check_input_guardrail(query, root)
                if blocked is not None:
                    return blocked

                with self._observe(
                    "hybrid-retrieval", "retriever", {"query": query, "filter": filter}
                ) as ret_span:
                    try:
                        retrieved = list(self.retriever.retrieve(query, filter=filter))
                    except Exception as exc:
                        self._update_span(ret_span, level="ERROR", status_message=str(exc))
                        logger.error("Retrieval step failed in RAGAgent: %s", exc)
                        raise
                    self._update_span(ret_span, output={"retrieved_count": len(retrieved)})

                if not retrieved:
                    return self._empty_stage_response(
                        root, "No documents retrieved for query; returning fallback answer"
                    )

                with self._observe(
                    "reranking", "chain", {"query": query, "candidate_count": len(retrieved)}
                ) as rerank_span:
                    try:
                        reranked = list(self.reranker.rerank(query, retrieved))
                    except Exception as exc:
                        self._update_span(rerank_span, level="ERROR", status_message=str(exc))
                        logger.error("Reranking step failed in RAGAgent: %s", exc)
                        raise
                    self._update_span(rerank_span, output={"reranked_count": len(reranked)})

                if not reranked:
                    return self._empty_stage_response(
                        root,
                        "No relevant documents remained after reranking; returning fallback answer",
                    )

                final_answer = self._synthesize_sync(query, reranked)
                self._update_span(
                    root,
                    output={"answer": final_answer, "document_count": len(reranked)},
                )
                return AgentResponse(answer=final_answer, documents=reranked)
        finally:
            self._flush_langfuse()

    async def aanswer(
        self,
        query: str,
        *,
        filter: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Async version of answer()."""
        self._validate_pipeline_inputs(query, filter)
        assert self.retriever is not None and self.reranker is not None

        try:
            with self._observe("rag-agent", "agent", {"query": query, "filter": filter}) as root:
                blocked = self._check_input_guardrail(query, root)
                if blocked is not None:
                    return blocked

                with self._observe(
                    "hybrid-retrieval", "retriever", {"query": query, "filter": filter}
                ) as ret_span:
                    try:
                        retrieved = list(
                            await asyncio.to_thread(self.retriever.retrieve, query, filter=filter)
                        )
                    except Exception as exc:
                        self._update_span(ret_span, level="ERROR", status_message=str(exc))
                        logger.error("Retrieval step failed in RAGAgent: %s", exc)
                        raise
                    self._update_span(ret_span, output={"retrieved_count": len(retrieved)})

                if not retrieved:
                    return self._empty_stage_response(
                        root, "No documents retrieved for query; returning fallback answer"
                    )

                with self._observe(
                    "reranking", "chain", {"query": query, "candidate_count": len(retrieved)}
                ) as rerank_span:
                    try:
                        reranked = list(await self.reranker.acompress_documents(retrieved, query))
                    except Exception as exc:
                        self._update_span(rerank_span, level="ERROR", status_message=str(exc))
                        logger.error("Async reranking step failed in RAGAgent: %s", exc)
                        raise
                    self._update_span(rerank_span, output={"reranked_count": len(reranked)})

                if not reranked:
                    return self._empty_stage_response(
                        root,
                        "No relevant documents remained after reranking; returning fallback answer",
                    )

                final_answer = await self._synthesize_async(query, reranked)
                self._update_span(
                    root,
                    output={"answer": final_answer, "document_count": len(reranked)},
                )
                return AgentResponse(answer=final_answer, documents=reranked)
        finally:
            await asyncio.to_thread(self._flush_langfuse)

    def generate_answer(
        self,
        query: str,
        documents: Iterable[Document],
    ) -> str:
        """Generate a grounded answer directly from pre-reranked Documents."""
        clean_docs = self._prepare_inputs(query, documents)
        in_check = self.guardrails.check_input(query)
        if not in_check.allowed:
            return in_check.response or FALLBACK_ANSWER
        if not clean_docs:
            return FALLBACK_ANSWER

        try:
            return self._synthesize_sync(query, clean_docs)
        finally:
            self._flush_langfuse()

    async def agenerate_answer(
        self,
        query: str,
        documents: Iterable[Document],
    ) -> str:
        """Async version of generate_answer()."""
        clean_docs = self._prepare_inputs(query, documents)
        in_check = self.guardrails.check_input(query)
        if not in_check.allowed:
            return in_check.response or FALLBACK_ANSWER
        if not clean_docs:
            return FALLBACK_ANSWER

        try:
            return await self._synthesize_async(query, clean_docs)
        finally:
            await asyncio.to_thread(self._flush_langfuse)

    def _check_input_guardrail(self, query: str, root: Any) -> AgentResponse | None:
        with self._observe("input-guardrail", "guardrail", {"query": query}) as guard_span:
            in_check = self.guardrails.check_input(query)
            self._update_span(
                guard_span,
                output={"allowed": in_check.allowed, "action": in_check.action},
                level="WARNING" if in_check.action == "block" else "DEFAULT",
            )
        if not in_check.allowed:
            reply = in_check.response or FALLBACK_ANSWER
            self._update_span(root, output={"answer": reply, "document_count": 0})
            return AgentResponse(answer=reply, documents=[])
        return None

    def _empty_stage_response(self, root: Any, message: str) -> AgentResponse:
        logger.warning(message)
        self._update_span(
            root,
            output={"answer": FALLBACK_ANSWER, "document_count": 0},
            level="WARNING",
        )
        return AgentResponse(answer=FALLBACK_ANSWER, documents=[])

    def _build_messages(
        self, query: str, documents: Sequence[Document]
    ) -> list[SystemMessage | HumanMessage]:
        return [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=_build_user_prompt(query, documents)),
        ]

    def _synthesize_sync(self, query: str, documents: Sequence[Document]) -> str:
        response = self._invoke_with_fallback(self._build_messages(query, documents))
        return self._extract_answer_text(response, len(documents))

    async def _synthesize_async(self, query: str, documents: Sequence[Document]) -> str:
        response = await self._ainvoke_with_fallback(self._build_messages(query, documents))
        return self._extract_answer_text(response, len(documents))

    def _invoke_with_fallback(
        self, messages: list[SystemMessage | HumanMessage]
    ) -> Any:
        config = self._langchain_config()
        try:
            return self.model.invoke(messages, config=config)
        except Exception as exc:
            if self.fallback_model is None:
                logger.error("Answer generation failed in RAGAgent: %s", exc)
                raise
            logger.warning("Primary model failed (%s); switching to fallback model", exc)
            try:
                return self.fallback_model.invoke(messages, config=config)
            except Exception as fallback_exc:
                logger.error("Fallback model also failed in RAGAgent: %s", fallback_exc)
                raise fallback_exc from exc

    async def _ainvoke_with_fallback(
        self, messages: list[SystemMessage | HumanMessage]
    ) -> Any:
        config = self._langchain_config()
        try:
            return await self.model.ainvoke(messages, config=config)
        except Exception as exc:
            if self.fallback_model is None:
                logger.error("Async answer generation failed in RAGAgent: %s", exc)
                raise
            logger.warning("Async primary model failed (%s); switching to fallback model", exc)
            try:
                return await self.fallback_model.ainvoke(messages, config=config)
            except Exception as fallback_exc:
                logger.error("Async fallback model also failed in RAGAgent: %s", fallback_exc)
                raise fallback_exc from exc

    def _observe(self, name: str, as_type: str, input_data: Any) -> Any:
        if self.langfuse is None:
            return nullcontext(None)
        try:
            return self.langfuse.start_as_current_observation(
                name=name,
                as_type=as_type,  # type: ignore[arg-type]
                input=input_data,
            )
        except Exception as exc:
            logger.warning("Failed to start Langfuse observation '%s': %s", name, exc)
            return nullcontext(None)

    @staticmethod
    def _update_span(span: Any, **kwargs: Any) -> None:
        if span is None:
            return
        try:
            span.update(**kwargs)
        except Exception as exc:
            logger.warning("Failed to update Langfuse observation: %s", exc)

    def _langchain_config(self) -> dict[str, Any] | None:
        if self.langfuse is None:
            return None
        try:
            handler = CallbackHandler(public_key=self._langfuse_public_key)
            return {"callbacks": [handler]}
        except Exception as exc:
            logger.warning("Failed to create Langfuse CallbackHandler: %s", exc)
            return None

    def _flush_langfuse(self) -> None:
        if self.langfuse is None:
            return
        try:
            self.langfuse.flush()
        except Exception as exc:
            logger.warning("Failed to flush Langfuse client: %s", exc)

    def _validate_pipeline_inputs(
        self,
        query: str,
        filter: dict[str, Any] | None,
    ) -> None:
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid query for RAGAgent: %r", query)
            raise ValueError("query must be a non-empty string")
        if filter is not None and not isinstance(filter, dict):
            logger.error("Invalid filter type for RAGAgent: %s", type(filter).__name__)
            raise TypeError("filter must be a dict or None")
        if self.retriever is None or self.reranker is None:
            logger.error("RAGAgent.answer() requires both retriever and reranker to be configured")
            raise ValueError("Both retriever and reranker must be provided to call answer()")

    def _prepare_inputs(
        self,
        query: str,
        documents: Iterable[Document],
    ) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid query for answer generation: %r", query)
            raise ValueError("query must be a non-empty string")
        if isinstance(documents, (str, bytes, Document, dict)) or not isinstance(
            documents, Iterable
        ):
            logger.error("Invalid documents container type: %s", type(documents).__name__)
            raise TypeError("documents must be an iterable of Document objects")

        clean_docs: list[Document] = []
        for idx, doc in enumerate(documents):
            if not isinstance(doc, Document):
                logger.error("Invalid item at documents[%d]: %s", idx, type(doc).__name__)
                raise TypeError(f"documents[{idx}] must be a Document")
            if not doc.page_content.strip():
                source = doc.metadata.get("source", f"index={idx}")
                logger.warning("Skipping empty reranked document at index %d (%s)", idx, source)
                continue
            clean_docs.append(doc)

        if not clean_docs:
            logger.warning("No usable reranked documents provided; returning fallback answer")
        return clean_docs

    def _extract_answer_text(self, response: Any, doc_count: int) -> str:
        raw_text = getattr(response, "text", "") or ""
        answer_text = raw_text.strip()
        if not answer_text:
            logger.warning("Agent returned empty answer text; returning fallback answer")
            return FALLBACK_ANSWER

        out_check = self.guardrails.check_output(answer_text)
        if not out_check.allowed:
            return out_check.response or self.guardrails.refusal_response

        logger.info(
            "Generated final answer from %d reranked documents (%d chars)",
            doc_count,
            len(answer_text),
        )
        return answer_text


def _build_user_prompt(query: str, documents: Sequence[Document]) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        header = f"[{idx}] source={source}" + (f" page={page}" if page is not None else "")
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    context = "\n\n---\n\n".join(blocks)
    return f"Context:\n{context}\n\nQuestion: {query.strip()}"
