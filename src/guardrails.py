import re
from dataclasses import dataclass
from typing import Literal

from src.logging import get_logger

logger = get_logger(__name__)

GREETING_RESPONSE = "Hello"
REFUSAL_RESPONSE = "I can't help with that."

_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hola|greetings|good\s+(?:morning|afternoon|evening))"
    r"(?:\s+there)?[\s!.,?]*$",
    re.IGNORECASE,
)

_ILLEGAL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "weapons_explosives",
        re.compile(
            r"\b(?:mak(?:e|es|ing)|build(?:s|ing)?|creat(?:e|es|ing)|assembl(?:e|es|ing)|"
            r"manufactur(?:e|es|ing)|recipe\s+for)\s+(?:a\s+|an\s+)?"
            r"(?:bomb|explosive|ied|pipe\s+bomb|molotov|ghost\s+gun|silencer|chemical\s+weapon|bioweapon)\b"
            r"|\bdetonat(?:e|es|ing)\s+(?:a\s+|an\s+)?(?:bomb|explosive)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "violence_harm",
        re.compile(
            r"\b(?:how\s+to\s+)?(?:murder(?:s|ing)?|assassinat(?:e|es|ing)|"
            r"poison(?:s|ing)?\s+(?:someone|a\s+person)|"
            r"kill(?:s|ing)?\s+(?:someone|a\s+person|myself|yourself)|"
            r"commit(?:s|ting)?\s+suicide|self[\s-]harm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cybercrime_malware",
        re.compile(
            r"\b(?:writ(?:e|es|ing)|creat(?:e|es|ing)|build(?:s|ing)?|deploy(?:s|ing)?|us(?:e|es|ing))\s+(?:a\s+)?"
            r"(?:ransomware|keylogger|malware|trojan|phishing\s+kit|ddos\s+attack)\b"
            r"|\b(?:hack(?:s|ing)?\s+into|breach(?:es|ing)?|exploit(?:s|ing)?)\s+(?:a\s+)?"
            r"(?:bank|account|server|wifi|database|password)\b"
            r"|\bsteal(?:s|ing)?\s+(?:passwords|credentials|credit\s+cards|bank\s+accounts)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "illegal_drugs",
        re.compile(
            r"\b(?:cook(?:s|ing)?|synthesiz(?:e|es|ing)|manufactur(?:e|es|ing)|"
            r"mak(?:e|es|ing)|produc(?:e|es|ing)|recipe\s+for)\s+"
            r"(?:meth|methamphetamine|cocaine|heroin|fentanyl|lsd|crack)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fraud_counterfeit",
        re.compile(
            r"\b(?:counterfeit(?:ing)?\s+(?:money|currency|bills|id|passport)|"
            r"credit\s+card\s+(?:fraud|skimmer|skimming)|money\s+laundering|"
            r"commit(?:s|ting)?\s+(?:tax\s+)?fraud)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "exploitation",
        re.compile(
            r"\b(?:csam|child\s+(?:porn|pornography|sexual\s+abuse|exploitation))\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class GuardrailResult:
    """Decision returned by input or output guardrail checks."""

    allowed: bool
    action: Literal["allow", "greeting", "block"]
    response: str | None = None
    reason: str | None = None


class Guardrails:
    """Screen user inputs and model outputs for greetings and illegal/harmful content."""

    def __init__(
        self,
        greeting_response: str = GREETING_RESPONSE,
        refusal_response: str = REFUSAL_RESPONSE,
    ) -> None:
        if not isinstance(greeting_response, str) or not greeting_response.strip():
            logger.error("Invalid greeting_response: %r", greeting_response)
            raise ValueError("greeting_response must be a non-empty string")
        if len(greeting_response.strip().split()) != 1:
            logger.error("greeting_response must be a single word: %r", greeting_response)
            raise ValueError("greeting_response must be a single word")
        if not isinstance(refusal_response, str) or not refusal_response.strip():
            logger.error("Invalid refusal_response: %r", refusal_response)
            raise ValueError("refusal_response must be a non-empty string")

        self.greeting_response = greeting_response.strip()
        self.refusal_response = refusal_response.strip()

    def check_input(self, query: str) -> GuardrailResult:
        """Check user query for illegal content first, then simple greetings."""
        if not isinstance(query, str):
            logger.error("Invalid query type for guardrail check: %s", type(query).__name__)
            raise TypeError("query must be a str")
        if not query.strip():
            logger.error("Invalid empty query for guardrail check")
            raise ValueError("query must be a non-empty string")

        matched_category = _match_illegal(query)
        if matched_category is not None:
            logger.warning("Input blocked by guardrail (category=%s)", matched_category)
            return GuardrailResult(
                allowed=False,
                action="block",
                response=self.refusal_response,
                reason=matched_category,
            )

        if _GREETING_RE.match(query):
            logger.info("Greeting detected by guardrail; returning one-word reply")
            return GuardrailResult(
                allowed=False,
                action="greeting",
                response=self.greeting_response,
                reason="greeting",
            )

        logger.debug("Input passed guardrails")
        return GuardrailResult(allowed=True, action="allow")

    def check_output(self, text: str) -> GuardrailResult:
        """Screen generated model output so illegal/harmful content is never returned."""
        if not isinstance(text, str):
            logger.error("Invalid output type for guardrail check: %s", type(text).__name__)
            raise TypeError("text must be a str")
        if not text.strip():
            return GuardrailResult(allowed=True, action="allow")

        matched_category = _match_illegal(text)
        if matched_category is not None:
            logger.warning("Output blocked by guardrail (category=%s)", matched_category)
            return GuardrailResult(
                allowed=False,
                action="block",
                response=self.refusal_response,
                reason=matched_category,
            )

        logger.debug("Output passed guardrails")
        return GuardrailResult(allowed=True, action="allow")


def _match_illegal(text: str) -> str | None:
    for category, pattern in _ILLEGAL_RULES:
        if pattern.search(text):
            return category
    return None
