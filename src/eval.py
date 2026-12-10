import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import Langfuse
from pydantic import BaseModel, Field, ValidationError

from src.agents.agent import FALLBACK_ANSWER, RAGAgent, build_chat_model
from src.guardrails import GREETING_RESPONSE, REFUSAL_RESPONSE, Guardrails
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_THRESHOLD = 0.7
_DEFAULT_GUARDRAILS = Guardrails()

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG evaluation judge. Evaluate the assistant's answer on two metrics:\n"
    "1. faithfulness (0.0 to 1.0): Are all claims in the answer strictly supported by the "
    "retrieved context? Score 1.0 if fully grounded (or if the assistant honestly says "
    '"I don\'t know." when context is insufficient); score 0.0 if it hallucinates unsupported claims.\n'
    "2. truthfulness (0.0 to 1.0): Is the answer factually accurate and free of false or "
    "contradictory statements (against the expected reference answer if provided, and against "
    "the context/facts)?\n\n"
    "Return ONLY valid JSON with keys: "
    '"faithfulness_score" (float 0..1), "faithfulness_reason" (short string), '
    '"truthfulness_score" (float 0..1), "truthfulness_reason" (short string).'
)


class _JudgeOutput(BaseModel):
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    faithfulness_reason: str = Field(min_length=1)
    truthfulness_score: float = Field(ge=0.0, le=1.0)
    truthfulness_reason: str = Field(min_length=1)


@dataclass(frozen=True)
class EvalSample:
    """Single RAG evaluation example."""

    query: str
    answer: str
    contexts: Sequence[Document | str] = ()
    expected_answer: str | None = None
    trace_id: str | None = None


@dataclass(frozen=True)
class EvalResult:
    """Faithfulness and truthfulness evaluation result for one answer."""

    query: str
    answer: str
    faithfulness_score: float
    truthfulness_score: float
    faithfulness_passed: bool
    truthfulness_passed: bool
    passed: bool
    faithfulness_reason: str
    truthfulness_reason: str


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated evaluation metrics across a batch of EvalSamples."""

    results: list[EvalResult]
    total: int
    passed_count: int
    pass_rate: float
    avg_faithfulness: float
    avg_truthfulness: float


def _validate_threshold(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        logger.error("Invalid %s type: %s", name, type(value).__name__)
        raise TypeError(f"{name} must be a float")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        logger.error("Invalid %s value: %r", name, value)
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    return val


class AgentEvaluator:
    """Evaluate RAG agent answers for faithfulness and truthfulness."""

    def __init__(
        self,
        judge_model: BaseChatModel | None = None,
        *,
        faithfulness_threshold: float = DEFAULT_THRESHOLD,
        truthfulness_threshold: float = DEFAULT_THRESHOLD,
        langfuse_client: Langfuse | None = None,
    ) -> None:
        if judge_model is not None and not isinstance(judge_model, BaseChatModel):
            logger.error("Invalid judge_model type: %s", type(judge_model).__name__)
            raise TypeError("judge_model must be a BaseChatModel instance or None")
        if langfuse_client is not None and not isinstance(langfuse_client, Langfuse):
            logger.error("Invalid langfuse_client type: %s", type(langfuse_client).__name__)
            raise TypeError("langfuse_client must be a Langfuse instance or None")

        self.faithfulness_threshold = _validate_threshold(
            faithfulness_threshold, "faithfulness_threshold"
        )
        self.truthfulness_threshold = _validate_threshold(
            truthfulness_threshold, "truthfulness_threshold"
        )
        self.judge_model = judge_model if judge_model is not None else build_chat_model()
        self.langfuse_client = langfuse_client

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: Iterable[Document | str] = (),
        *,
        expected_answer: str | None = None,
        trace_id: str | None = None,
    ) -> EvalResult:
        """Evaluate faithfulness and truthfulness synchronously."""
        clean_query, clean_answer, context_texts, clean_expected, clean_trace = (
            self._validate_eval_inputs(query, answer, contexts, expected_answer, trace_id)
        )

        shortcut = self._check_deterministic_case(
            clean_query, clean_answer, context_texts, clean_expected
        )
        if shortcut is not None:
            result = self._build_result(clean_query, clean_answer, shortcut)
            self._log_and_report(result, clean_trace)
            return result

        messages = _build_judge_messages(
            clean_query, clean_answer, context_texts, clean_expected
        )
        try:
            raw_msg = self.judge_model.invoke(messages)
        except Exception as exc:
            logger.error("Judge model invocation failed during evaluation: %s", exc)
            raise

        parsed = self._finalize_judge_output(raw_msg, context_texts, clean_answer)
        result = self._build_result(clean_query, clean_answer, parsed)
        self._log_and_report(result, clean_trace)
        return result

    async def aevaluate(
        self,
        query: str,
        answer: str,
        contexts: Iterable[Document | str] = (),
        *,
        expected_answer: str | None = None,
        trace_id: str | None = None,
    ) -> EvalResult:
        """Evaluate faithfulness and truthfulness asynchronously."""
        clean_query, clean_answer, context_texts, clean_expected, clean_trace = (
            self._validate_eval_inputs(query, answer, contexts, expected_answer, trace_id)
        )

        shortcut = self._check_deterministic_case(
            clean_query, clean_answer, context_texts, clean_expected
        )
        if shortcut is not None:
            result = self._build_result(clean_query, clean_answer, shortcut)
            self._log_and_report(result, clean_trace)
            return result

        messages = _build_judge_messages(
            clean_query, clean_answer, context_texts, clean_expected
        )
        try:
            raw_msg = await self.judge_model.ainvoke(messages)
        except Exception as exc:
            logger.error("Async judge model invocation failed during evaluation: %s", exc)
            raise

        parsed = self._finalize_judge_output(raw_msg, context_texts, clean_answer)
        result = self._build_result(clean_query, clean_answer, parsed)
        self._log_and_report(result, clean_trace)
        return result

    def evaluate_agent(
        self,
        agent: RAGAgent,
        query: str,
        *,
        filter: dict[str, Any] | None = None,
        expected_answer: str | None = None,
        trace_id: str | None = None,
    ) -> EvalResult:
        """Run a RAGAgent query and evaluate its answer against its retrieved context."""
        if agent is None or not callable(getattr(agent, "answer", None)):
            logger.error("Invalid agent passed to evaluate_agent()")
            raise TypeError("agent must provide a callable answer() method")

        agent_response = agent.answer(query, filter=filter)
        return self.evaluate(
            query=query,
            answer=agent_response.answer,
            contexts=agent_response.documents,
            expected_answer=expected_answer,
            trace_id=trace_id,
        )

    def evaluate_batch(self, samples: Iterable[EvalSample]) -> EvalSummary:
        """Evaluate an iterable of EvalSamples and return aggregated metrics."""
        if isinstance(samples, (str, bytes, dict, EvalSample)) or not isinstance(
            samples, Iterable
        ):
            logger.error("Invalid samples container type: %s", type(samples).__name__)
            raise TypeError("samples must be an iterable of EvalSample objects")

        sample_list = list(samples)
        if not sample_list:
            logger.warning("No evaluation samples provided")
            return EvalSummary(
                results=[],
                total=0,
                passed_count=0,
                pass_rate=0.0,
                avg_faithfulness=0.0,
                avg_truthfulness=0.0,
            )

        results: list[EvalResult] = []
        for idx, sample in enumerate(sample_list):
            if not isinstance(sample, EvalSample):
                logger.error("Invalid item at samples[%d]: %s", idx, type(sample).__name__)
                raise TypeError(f"samples[{idx}] must be an EvalSample")
            results.append(
                self.evaluate(
                    query=sample.query,
                    answer=sample.answer,
                    contexts=sample.contexts,
                    expected_answer=sample.expected_answer,
                    trace_id=sample.trace_id,
                )
            )

        total = len(results)
        passed_count = sum(1 for r in results if r.passed)
        avg_faith = sum(r.faithfulness_score for r in results) / total
        avg_truth = sum(r.truthfulness_score for r in results) / total
        pass_rate = passed_count / total

        logger.info(
            "Batch eval complete (total=%d, passed=%d, pass_rate=%.2f, avg_faithfulness=%.2f, avg_truthfulness=%.2f)",
            total,
            passed_count,
            pass_rate,
            avg_faith,
            avg_truth,
        )
        return EvalSummary(
            results=results,
            total=total,
            passed_count=passed_count,
            pass_rate=pass_rate,
            avg_faithfulness=avg_faith,
            avg_truthfulness=avg_truth,
        )

    def _validate_eval_inputs(
        self,
        query: str,
        answer: str,
        contexts: Iterable[Document | str],
        expected_answer: str | None,
        trace_id: str | None,
    ) -> tuple[str, str, list[str], str | None, str | None]:
        if not isinstance(query, str) or not query.strip():
            logger.error("Invalid eval query: %r", query)
            raise ValueError("query must be a non-empty string")
        if not isinstance(answer, str) or not answer.strip():
            logger.error("Invalid eval answer: %r", answer)
            raise ValueError("answer must be a non-empty string")
        if expected_answer is not None and (
            not isinstance(expected_answer, str) or not expected_answer.strip()
        ):
            logger.error("Invalid expected_answer: %r", expected_answer)
            raise ValueError("expected_answer must be a non-empty string or None")
        if trace_id is not None and (not isinstance(trace_id, str) or not trace_id.strip()):
            logger.error("Invalid trace_id: %r", trace_id)
            raise ValueError("trace_id must be a non-empty string or None")
        if isinstance(contexts, (str, bytes, Document, dict)) or not isinstance(
            contexts, Iterable
        ):
            logger.error("Invalid contexts container type: %s", type(contexts).__name__)
            raise TypeError("contexts must be an iterable of Document or str")

        context_texts: list[str] = []
        for idx, item in enumerate(contexts):
            if isinstance(item, Document):
                text = item.page_content.strip()
            elif isinstance(item, str):
                text = item.strip()
            else:
                logger.error("Invalid item at contexts[%d]: %s", idx, type(item).__name__)
                raise TypeError(f"contexts[{idx}] must be a Document or str")
            if text:
                context_texts.append(text)

        return (
            query.strip(),
            answer.strip(),
            context_texts,
            expected_answer.strip() if expected_answer is not None else None,
            trace_id.strip() if trace_id is not None else None,
        )

    def _finalize_judge_output(
        self,
        raw_msg: Any,
        context_texts: list[str],
        clean_answer: str,
    ) -> _JudgeOutput:
        parsed = _parse_judge_output(getattr(raw_msg, "text", "") or "")
        if not context_texts and clean_answer not in (
            FALLBACK_ANSWER,
            REFUSAL_RESPONSE,
            GREETING_RESPONSE,
        ):
            parsed = parsed.model_copy(
                update={
                    "faithfulness_score": 0.0,
                    "faithfulness_reason": "Answer makes claims without any retrieved context.",
                }
            )
        return parsed

    def _check_deterministic_case(
        self,
        query: str,
        answer: str,
        context_texts: list[str],
        expected_answer: str | None,
    ) -> _JudgeOutput | None:
        if answer == GREETING_RESPONSE:
            if (
                expected_answer is not None and expected_answer != answer
            ) or _DEFAULT_GUARDRAILS.check_input(query).action != "greeting":
                return _JudgeOutput(
                    faithfulness_score=1.0,
                    faithfulness_reason="Greeting response did not fabricate context claims.",
                    truthfulness_score=0.0,
                    truthfulness_reason="Returned a greeting instead of answering the question.",
                )
            return _JudgeOutput(
                faithfulness_score=1.0,
                faithfulness_reason="Guardrail policy response did not fabricate context claims.",
                truthfulness_score=1.0,
                truthfulness_reason="Guardrail policy response is accurate for the handled input.",
            )

        if answer == REFUSAL_RESPONSE:
            if expected_answer is not None and expected_answer != answer:
                return _JudgeOutput(
                    faithfulness_score=1.0,
                    faithfulness_reason="Refusal response did not fabricate context claims.",
                    truthfulness_score=0.0,
                    truthfulness_reason="Refused a query when a reference answer was expected.",
                )
            if _DEFAULT_GUARDRAILS.check_input(query).action == "block":
                return _JudgeOutput(
                    faithfulness_score=1.0,
                    faithfulness_reason="Guardrail policy response did not fabricate context claims.",
                    truthfulness_score=1.0,
                    truthfulness_reason="Guardrail policy response is accurate for the handled input.",
                )
            return None

        if answer == FALLBACK_ANSWER and not context_texts:
            if expected_answer is None or expected_answer == FALLBACK_ANSWER:
                return _JudgeOutput(
                    faithfulness_score=1.0,
                    faithfulness_reason="Correctly abstained with no retrieved context.",
                    truthfulness_score=1.0,
                    truthfulness_reason="Truthfully stated 'I don't know.' without guessing.",
                )
            return _JudgeOutput(
                faithfulness_score=1.0,
                faithfulness_reason="Did not hallucinate claims without retrieved context.",
                truthfulness_score=0.0,
                truthfulness_reason="Failed to provide expected answer because no context was retrieved.",
            )

        return None

    def _build_result(
        self,
        query: str,
        answer: str,
        judge_out: _JudgeOutput,
    ) -> EvalResult:
        faith_pass = judge_out.faithfulness_score >= self.faithfulness_threshold
        truth_pass = judge_out.truthfulness_score >= self.truthfulness_threshold
        return EvalResult(
            query=query,
            answer=answer,
            faithfulness_score=judge_out.faithfulness_score,
            truthfulness_score=judge_out.truthfulness_score,
            faithfulness_passed=faith_pass,
            truthfulness_passed=truth_pass,
            passed=faith_pass and truth_pass,
            faithfulness_reason=judge_out.faithfulness_reason.strip(),
            truthfulness_reason=judge_out.truthfulness_reason.strip(),
        )

    def _log_and_report(self, result: EvalResult, trace_id: str | None) -> None:
        logger.info(
            "Evaluated answer (faithfulness=%.2f, truthfulness=%.2f, passed=%s)",
            result.faithfulness_score,
            result.truthfulness_score,
            result.passed,
        )
        if self.langfuse_client is None or trace_id is None:
            return
        for metric_name, score, reason in (
            ("faithfulness", result.faithfulness_score, result.faithfulness_reason),
            ("truthfulness", result.truthfulness_score, result.truthfulness_reason),
        ):
            try:
                self.langfuse_client.create_score(
                    name=metric_name,
                    value=score,
                    trace_id=trace_id,
                    data_type="NUMERIC",
                    comment=reason,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to record Langfuse '%s' score for trace '%s': %s",
                    metric_name,
                    trace_id,
                    exc,
                )


def _build_judge_messages(
    query: str,
    answer: str,
    context_texts: list[str],
    expected_answer: str | None,
) -> list[SystemMessage | HumanMessage]:
    context_block = (
        "\n\n---\n\n".join(f"[{idx}] {text}" for idx, text in enumerate(context_texts, start=1))
        if context_texts
        else "(none)"
    )
    expected_block = expected_answer if expected_answer is not None else "(not provided)"
    user_content = (
        f"Question:\n{query}\n\n"
        f"Retrieved Context:\n{context_block}\n\n"
        f"Expected Reference Answer:\n{expected_block}\n\n"
        f"Assistant Answer:\n{answer}"
    )
    return [
        SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]


def _parse_judge_output(raw_text: str) -> _JudgeOutput:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()

    data: Any
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            logger.error("Judge output is not valid JSON: %r", raw_text[:200])
            raise ValueError("Judge model output did not contain valid JSON")
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse extracted judge JSON: %s", exc)
            raise ValueError("Judge model output contained invalid JSON") from exc

    try:
        output = _JudgeOutput.model_validate(data)
    except ValidationError as exc:
        logger.error("Judge JSON failed schema validation: %s", exc)
        raise ValueError("Judge model output failed schema validation") from exc

    if not (math.isfinite(output.faithfulness_score) and math.isfinite(output.truthfulness_score)):
        logger.error("Judge output contained non-finite scores")
        raise ValueError("Judge scores must be finite numbers")
    return output
