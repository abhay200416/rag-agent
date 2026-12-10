import asyncio
import logging
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langfuse import Langfuse
from pydantic import AnyHttpUrl, SecretStr

from src.agents.agent import (
    FALLBACK_ANSWER,
    AgentResponse,
    RAGAgent,
    build_chat_model,
    build_fallback_chat_model,
    build_langfuse_client,
)
from src.data_ingestion.embedding import ChromaEmbeddingStore
from src.retrieval.reranking import DocumentReranker
from src.retrieval.retrieval import HybridRetriever


class TopicEmbeddings(Embeddings):
    """Minimal embeddings stub implementing embed_documents and embed_query."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [float("chunk" in lower or "600" in lower), float("banana" in lower), 0.1]


class ScoreThresholdCompressor(BaseDocumentCompressor):
    """Fake reranker that filters out low-overlap documents via score threshold."""

    top_n: int = 5
    min_overlap: int = 1

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        terms = set(query.lower().split())
        out: list[Document] = []
        for doc in documents:
            overlap = len(terms & set(doc.page_content.lower().split()))
            if overlap >= self.min_overlap:
                out.append(
                    doc.model_copy(update={"metadata": {**doc.metadata, "relevance_score": float(overlap)}})
                )
        out.sort(key=lambda d: d.metadata["relevance_score"], reverse=True)
        return out[: self.top_n]


def test_end_to_end_rag_agent_answers_and_async(caplog: pytest.LogCaptureFixture) -> None:
    docs = [
        Document(
            page_content="The chunk size is 600 characters with 100 overlap.",
            metadata={"source": "chunking.py", "page": 1},
        ),
        Document(
            page_content="Bananas are yellow tropical fruits.",
            metadata={"source": "fruit.txt", "page": 2},
        ),
    ]

    with ChromaEmbeddingStore(collection_name="agent_e2e", embeddings=TopicEmbeddings()) as store:
        store.add_documents(docs)
        retriever = HybridRetriever(store, k=20)
        reranker = DocumentReranker(ScoreThresholdCompressor(), top_n=5)
        fake_llm = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(content="The chunk size is 600 characters with 100 overlap."),
                    AIMessage(content="The chunk size is 600 characters with 100 overlap."),
                ]
            )
        )
        agent = RAGAgent(retriever=retriever, reranker=reranker, model=fake_llm)

        with caplog.at_level(logging.INFO, logger="src.agents.agent"):
            result = agent.answer("What is the chunk size 600?")
            async_result = asyncio.run(agent.aanswer("What is the chunk size 600?"))

    assert isinstance(result, AgentResponse)
    assert str(result) == "The chunk size is 600 characters with 100 overlap."
    assert len(result.documents) == 1
    assert result.documents[0].metadata["source"] == "chunking.py"
    assert async_result == result
    assert "Generated final answer from 1 reranked documents" in caplog.text


def test_agent_returns_idk_when_no_retrievals_or_empty_model_output(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Empty retrieval short-circuits before calling LLM
    empty_retriever = MagicMock()
    empty_retriever.retrieve.return_value = []
    reranker = DocumentReranker(ScoreThresholdCompressor(), top_n=5)
    never_called_llm = GenericFakeChatModel(messages=iter([]))

    agent = RAGAgent(retriever=empty_retriever, reranker=reranker, model=never_called_llm)
    with caplog.at_level(logging.WARNING, logger="src.agents.agent"):
        res1 = agent.answer("unknown topic")
    assert res1.answer == FALLBACK_ANSWER == "I don't know."
    assert res1.documents == []
    assert "No documents retrieved" in caplog.text

    # 2. Reranker eliminates all irrelevant docs -> short-circuits before LLM
    irrelevant_retriever = MagicMock()
    irrelevant_retriever.retrieve.return_value = [
        Document(page_content="unrelated weather report", metadata={"source": "w.txt"})
    ]
    strict_reranker = DocumentReranker(ScoreThresholdCompressor(min_overlap=2), top_n=5)
    agent2 = RAGAgent(retriever=irrelevant_retriever, reranker=strict_reranker, model=never_called_llm)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.agents.agent"):
        res2 = agent2.answer("quantum physics")
    assert res2.answer == "I don't know."
    assert res2.documents == []
    assert "No relevant documents remained after reranking" in caplog.text

    # 3. Direct generate_answer with empty/whitespace docs -> "I don't know."
    assert agent2.generate_answer("q", [Document(page_content="   ")]) == "I don't know."

    # 4. Empty LLM response falls back to "I don't know."
    blank_llm = GenericFakeChatModel(messages=iter([AIMessage(content="   ")]))
    agent3 = RAGAgent(model=blank_llm)
    assert agent3.generate_answer("q", [Document(page_content="some context")]) == "I don't know."


def test_build_chat_model_uses_settings_without_leaking_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(
        model_1="gemini-3.5-flash-lite",
        google_api_key=SecretStr("AIza-secret-chat-key"),
    )

    with caplog.at_level(logging.INFO, logger="src.agents.agent"):
        with (
            patch("src.agents.agent.get_settings", return_value=fake_settings),
            patch("src.agents.agent.ChatGoogleGenerativeAI") as mock_chat,
        ):
            mock_chat.return_value = GenericFakeChatModel(messages=iter([]))
            model = build_chat_model()
            assert model is mock_chat.return_value
            mock_chat.assert_called_once_with(
                model="gemini-3.5-flash-lite",
                api_key="AIza-secret-chat-key",
                temperature=0.0,
            )

    assert "AIza-secret-chat-key" not in caplog.text
    assert "Initialized ChatGoogleGenerativeAI" in caplog.text


def test_build_fallback_chat_model_and_default_agent_wiring(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(
        model_1="gemini-3.5-flash-lite",
        model_2="nvidia/nemotron-3-ultra-550b-a55b",
        google_api_key=SecretStr("AIza-secret-chat-key"),
        nvidia_api_key=SecretStr("nvapi-secret-fallback-key"),
    )

    with caplog.at_level(logging.INFO, logger="src.agents.agent"):
        with (
            patch("src.agents.agent.get_settings", return_value=fake_settings),
            patch("src.agents.agent.ChatNVIDIA") as mock_nv,
        ):
            mock_nv.return_value = GenericFakeChatModel(messages=iter([]))
            fb_model = build_fallback_chat_model()
            assert fb_model is mock_nv.return_value
            mock_nv.assert_called_once_with(
                model="nvidia/nemotron-3-ultra-550b-a55b",
                api_key="nvapi-secret-fallback-key",
                temperature=0.0,
            )

        fake_primary = GenericFakeChatModel(messages=iter([]))
        fake_fb = GenericFakeChatModel(messages=iter([]))
        fake_lf = Langfuse(
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
            base_url="https://jp.cloud.langfuse.com",
            tracing_enabled=False,
        )
        with (
            patch("src.agents.agent.build_chat_model", return_value=fake_primary) as mock_b1,
            patch("src.agents.agent.build_fallback_chat_model", return_value=fake_fb) as mock_b2,
            patch("src.agents.agent.build_langfuse_client", return_value=fake_lf) as mock_lf,
        ):
            default_agent = RAGAgent()
            mock_b1.assert_called_once_with()
            mock_b2.assert_called_once_with()
            mock_lf.assert_called_once_with()
            assert default_agent.model is fake_primary
            assert default_agent.fallback_model is fake_fb
            assert default_agent.langfuse is fake_lf

    assert "nvapi-secret-fallback-key" not in caplog.text
    assert "Initialized ChatNVIDIA fallback" in caplog.text


def test_build_langfuse_client_and_observability_tracing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_settings = SimpleNamespace(
        langfuse_public_key="pk-lf-from-env",
        langfuse_secret_key=SecretStr("sk-lf-secret-value"),
        langfuse_base_url=AnyHttpUrl("https://jp.cloud.langfuse.com"),
    )

    with caplog.at_level(logging.INFO, logger="src.agents.agent"):
        with (
            patch("src.agents.agent.get_settings", return_value=fake_settings),
            patch("src.agents.agent.Langfuse") as mock_lf_cls,
        ):
            mock_lf_cls.return_value = MagicMock(spec=Langfuse)
            client = build_langfuse_client()
            assert client is mock_lf_cls.return_value
            mock_lf_cls.assert_called_once_with(
                public_key="pk-lf-from-env",
                secret_key="sk-lf-secret-value",
                base_url="https://jp.cloud.langfuse.com",
                tracing_enabled=True,
            )

    assert "sk-lf-secret-value" not in caplog.text
    assert "Initialized Langfuse observability client" in caplog.text

    # Real disabled Langfuse client + CallbackHandler path in answer() & aanswer()
    lf = Langfuse(
        public_key="pk-lf-trace-test",
        secret_key="sk-lf-trace-test",
        base_url="https://jp.cloud.langfuse.com",
        tracing_enabled=False,
    )
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        Document(page_content="Langfuse traces RAG steps.", metadata={"source": "lf.txt"})
    ]
    reranker = DocumentReranker(ScoreThresholdCompressor(), top_n=5)
    llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Langfuse traces RAG steps."),
                AIMessage(content="Async Langfuse traces RAG steps."),
            ]
        )
    )
    traced_agent = RAGAgent(
        retriever=retriever,
        reranker=reranker,
        model=llm,
        langfuse_client=lf,
    )
    with patch.object(lf, "flush", side_effect=RuntimeError("network timeout")) as mock_flush:
        res = traced_agent.answer("How does Langfuse trace?")
        ares = asyncio.run(traced_agent.aanswer("How does Langfuse trace?"))

    assert res.answer == "Langfuse traces RAG steps."
    assert ares.answer == "Async Langfuse traces RAG steps."
    assert mock_flush.call_count == 2


def test_build_langfuse_client_errors(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.agents.agent"):
        with pytest.raises(ValueError):
            build_langfuse_client(public_key="  ", secret_key="sk", base_url="https://x.com")
        with pytest.raises(ValueError):
            build_langfuse_client(public_key="pk", secret_key="  ", base_url="https://x.com")
        with pytest.raises(ValueError):
            build_langfuse_client(public_key="pk", secret_key="sk", base_url="  ")
    assert len(caplog.records) == 3


def test_primary_failure_uses_fallback_model_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingChatModel(GenericFakeChatModel):
        def _generate(self, *args, **kwargs):  # type: ignore[override]
            raise RuntimeError("primary quota exceeded")

        async def _agenerate(self, *args, **kwargs):  # type: ignore[override]
            raise RuntimeError("primary quota exceeded")

    primary = FailingChatModel(messages=iter([]))
    fallback = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Fallback answer from Nemotron."),
                AIMessage(content="Async fallback answer from Nemotron."),
            ]
        )
    )
    agent = RAGAgent(model=primary, fallback_model=fallback)
    docs = [Document(page_content="Nemotron fallback context", metadata={"source": "doc.txt"})]

    with caplog.at_level(logging.WARNING, logger="src.agents.agent"):
        sync_ans = agent.generate_answer("What is this?", docs)
        async_ans = asyncio.run(agent.agenerate_answer("What is this?", docs))

    assert sync_ans == "Fallback answer from Nemotron."
    assert async_ans == "Async fallback answer from Nemotron."
    assert "switching to fallback model" in caplog.text

    both_fail = RAGAgent(model=primary, fallback_model=primary)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="src.agents.agent"):
        with pytest.raises(RuntimeError, match="primary quota exceeded"):
            both_fail.generate_answer("What is this?", docs)
    assert "Fallback model also failed" in caplog.text


def test_validation_and_error_logging(caplog: pytest.LogCaptureFixture) -> None:
    fake_llm = GenericFakeChatModel(messages=iter([]))

    with caplog.at_level(logging.ERROR, logger="src.agents.agent"):
        with pytest.raises(TypeError):
            build_chat_model(temperature=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            build_chat_model(temperature=3.0)
        with pytest.raises(ValueError):
            build_chat_model(model="  ", api_key="k")
        with pytest.raises(ValueError):
            build_chat_model(model="gemini-3.5-flash-lite", api_key="  ")

        with pytest.raises(TypeError):
            RAGAgent(retriever="bad", model=fake_llm)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RAGAgent(reranker="bad", model=fake_llm)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RAGAgent(model="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RAGAgent(model=fake_llm, fallback_model="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            RAGAgent(model=fake_llm, langfuse_client="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RAGAgent(model=fake_llm, system_prompt="  ")

        no_pipeline = RAGAgent(model=fake_llm)
        with pytest.raises(ValueError):
            no_pipeline.answer("valid question")
        with pytest.raises(ValueError):
            no_pipeline.generate_answer("   ", [Document(page_content="x")])
        with pytest.raises(TypeError):
            no_pipeline.generate_answer("ok", Document(page_content="x"))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            no_pipeline.generate_answer("ok", ["not-a-doc"])  # type: ignore[list-item]

        failing_retriever = MagicMock()
        failing_retriever.retrieve.side_effect = RuntimeError("chroma failed")
        failing_agent = RAGAgent(
            retriever=failing_retriever,
            reranker=DocumentReranker(ScoreThresholdCompressor()),
            model=fake_llm,
        )
        with pytest.raises(RuntimeError, match="chroma failed"):
            failing_agent.answer("what is rag")

    assert "Retrieval step failed in RAGAgent" in caplog.text
