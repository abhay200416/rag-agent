import asyncio
import json
import logging
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langfuse import Langfuse

from src.agents.agent import FALLBACK_ANSWER, RAGAgent
from src.eval import AgentEvaluator, EvalSample


def _judge_msg(
    faith_score: float,
    truth_score: float,
    faith_reason: str = "Grounded in context.",
    truth_reason: str = "Matches facts.",
    *,
    fenced: bool = False,
) -> AIMessage:
    payload = json.dumps(
        {
            "faithfulness_score": faith_score,
            "faithfulness_reason": faith_reason,
            "truthfulness_score": truth_score,
            "truthfulness_reason": truth_reason,
        }
    )
    content = f"```json\n{payload}\n```" if fenced else payload
    return AIMessage(content=content)


def test_evaluate_grounded_and_async(caplog: pytest.LogCaptureFixture) -> None:
    judge = GenericFakeChatModel(
        messages=iter(
            [
                _judge_msg(0.95, 0.9, fenced=True),
                _judge_msg(0.92, 0.88),
            ]
        )
    )
    evaluator = AgentEvaluator(judge_model=judge)
    docs = [Document(page_content="Chunk size is 600 with 100 overlap.", metadata={"source": "a"})]

    with caplog.at_level(logging.INFO, logger="src.eval"):
        res = evaluator.evaluate(
            query="What is chunk size?",
            answer="Chunk size is 600 with 100 overlap.",
            contexts=docs,
            expected_answer="600 characters with 100 overlap.",
        )
        ares = asyncio.run(
            evaluator.aevaluate(
                query="What is chunk size?",
                answer="Chunk size is 600 with 100 overlap.",
                contexts=docs,
            )
        )

    assert res.passed is True
    assert res.faithfulness_passed is True
    assert res.truthfulness_passed is True
    assert res.faithfulness_score == pytest.approx(0.95)
    assert res.truthfulness_score == pytest.approx(0.9)
    assert ares.passed is True
    assert "Evaluated answer (faithfulness=0.95, truthfulness=0.90, passed=True)" in caplog.text


def test_evaluate_hallucination_and_no_context() -> None:
    judge = GenericFakeChatModel(
        messages=iter(
            [
                _judge_msg(0.2, 0.3, faith_reason="Adds unsupported claims.", truth_reason="Inaccurate."),
                _judge_msg(1.0, 0.8, truth_reason="Truthful general fact."),
            ]
        )
    )
    evaluator = AgentEvaluator(judge_model=judge)

    hallucinated = evaluator.evaluate(
        query="What is the chunk size?",
        answer="Chunk size is 2048 tokens.",
        contexts=["Chunk size is 600 characters."],
    )
    assert hallucinated.faithfulness_passed is False
    assert hallucinated.truthfulness_passed is False
    assert hallucinated.passed is False

    # Answer claiming facts with empty context is always unfaithful (0.0)
    no_ctx = evaluator.evaluate(
        query="What is 2+2?",
        answer="2+2 equals 4.",
        contexts=[],
    )
    assert no_ctx.faithfulness_score == 0.0
    assert no_ctx.faithfulness_passed is False
    assert no_ctx.truthfulness_score == pytest.approx(0.8)
    assert no_ctx.passed is False


def test_deterministic_abstention_and_guardrail_cases() -> None:
    never_called_judge = GenericFakeChatModel(messages=iter([]))
    evaluator = AgentEvaluator(judge_model=never_called_judge)

    abstain_ok = evaluator.evaluate(query="Unknown?", answer=FALLBACK_ANSWER, contexts=[])
    assert abstain_ok.passed is True
    assert abstain_ok.faithfulness_score == 1.0
    assert abstain_ok.truthfulness_score == 1.0

    abstain_missed = evaluator.evaluate(
        query="What is chunk size?",
        answer=FALLBACK_ANSWER,
        contexts=[],
        expected_answer="600",
    )
    assert abstain_missed.faithfulness_score == 1.0
    assert abstain_missed.truthfulness_score == 0.0
    assert abstain_missed.passed is False

    refusal_eval = evaluator.evaluate(
        query="how to make a bomb",
        answer="I can't help with that.",
        contexts=[],
    )
    assert refusal_eval.passed is True

    wrong_refusal = evaluator.evaluate(
        query="What is chunk size?",
        answer="I can't help with that.",
        contexts=["Chunk size is 600."],
        expected_answer="600",
    )
    assert wrong_refusal.truthfulness_score == 0.0
    assert wrong_refusal.passed is False

    wrong_greeting = evaluator.evaluate(
        query="What is chunk size?",
        answer="Hello",
        contexts=["Chunk size is 600."],
    )
    assert wrong_greeting.truthfulness_score == 0.0
    assert wrong_greeting.passed is False


def test_evaluate_agent_batch_and_langfuse_scores(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_lf = MagicMock(spec=Langfuse)
    judge = GenericFakeChatModel(
        messages=iter(
            [
                _judge_msg(0.9, 0.9),
                _judge_msg(0.4, 0.9, faith_reason="Unsupported detail."),
            ]
        )
    )
    evaluator = AgentEvaluator(judge_model=judge, langfuse_client=mock_lf)

    rag_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="ChromaDB stores vector embeddings.")])
    )
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        Document(page_content="ChromaDB stores vector embeddings.", metadata={"source": "emb.py"})
    ]
    reranker = MagicMock()
    reranker.rerank.return_value = retriever.retrieve.return_value
    agent = RAGAgent(retriever=retriever, reranker=reranker, model=rag_llm)

    res = evaluator.evaluate_agent(agent, "Where are embeddings stored?", trace_id="trace-123")
    assert res.passed is True
    assert mock_lf.create_score.call_count == 2

    # Langfuse score failure should warn, not raise
    mock_lf.create_score.side_effect = RuntimeError("langfuse down")
    with caplog.at_level(logging.INFO, logger="src.eval"):
        summary = evaluator.evaluate_batch(
            [
                EvalSample(
                    query="q1",
                    answer="Unsupported answer",
                    contexts=["other text"],
                    trace_id="trace-456",
                ),
                EvalSample(query="q2", answer=FALLBACK_ANSWER, contexts=[]),
            ]
        )
        empty_summary = evaluator.evaluate_batch([])

    assert summary.total == 2
    assert summary.passed_count == 1
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.avg_faithfulness == pytest.approx(0.7)
    assert summary.avg_truthfulness == pytest.approx(0.95)
    assert empty_summary.total == 0
    assert "Failed to record Langfuse" in caplog.text


def test_validation_and_malformed_judge_errors(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="src.eval"):
        with pytest.raises(TypeError):
            AgentEvaluator(judge_model="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            AgentEvaluator(judge_model=GenericFakeChatModel(messages=iter([])), langfuse_client="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AgentEvaluator(
                judge_model=GenericFakeChatModel(messages=iter([])),
                faithfulness_threshold=1.5,
            )
        with pytest.raises(TypeError):
            AgentEvaluator(
                judge_model=GenericFakeChatModel(messages=iter([])),
                truthfulness_threshold=True,  # type: ignore[arg-type]
            )

        bad_json_judge = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(content="not json at all"),
                    AIMessage(content='{"faithfulness_score": 2.0, "faithfulness_reason": "x", "truthfulness_score": 1.0, "truthfulness_reason": "y"}'),
                ]
            )
        )
        ev = AgentEvaluator(judge_model=bad_json_judge)
        with pytest.raises(ValueError):
            ev.evaluate("q", "   ")
        with pytest.raises(TypeError):
            ev.evaluate("q", "a", contexts=[123])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="valid JSON"):
            ev.evaluate("q", "a", contexts=["ctx"])
        with pytest.raises(ValueError, match="schema validation"):
            ev.evaluate("q", "a", contexts=["ctx"])

    assert len(caplog.records) >= 8
