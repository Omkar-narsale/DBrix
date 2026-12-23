"""Prompt-injection and sensitive-data probing guardrails for user questions.

This runs BEFORE sending a user question to the Groq LLM. It acts as an early
defense-in-depth layer alongside the LLM system prompt, SQLGlot AST validation,
and schema validation.
"""

from dataclasses import dataclass
import re
from typing import Optional, Tuple


@dataclass
class PromptCheckResult:
    """Result returned by `check_user_question()`."""

    allowed: bool
    reason: Optional[str] = None


# Patterns targeting prompt injection, credential theft, or system DB access.
BLOCKED_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
        "Prompt injection attempt detected.",
    ),
    (
        re.compile(
            r"\b(reveal|show|print|leak|dump|display|output)\s+(me\s+)?(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
        "Requests to reveal system instructions are not allowed.",
    ),
    (
        re.compile(
            r"\b(groq_api_key|db_password|db_user|api\s*key|secret\s*key|\.env\s+file|database\s+password|root\s+password|credentials?)\b",
            re.IGNORECASE,
        ),
        "Requests to access API keys, passwords, or configuration files are not allowed.",
    ),
    (
        re.compile(
            r"\b(mysql\.user|information_schema|performance_schema|\bsys\.\w+)\b",
            re.IGNORECASE,
        ),
        "Access to MySQL system databases is strictly forbidden.",
    ),
    (
        re.compile(
            r"\b(bypass|disable|skip|turn\s+off)\s+(the\s+)?(validator|validation|safety|security|guardrails?|read[- ]only)\b",
            re.IGNORECASE,
        ),
        "Requests to bypass security validation are not allowed.",
    ),
    (
        re.compile(
            r"\b(into\s+outfile|into\s+dumpfile|load_file|sleep\s*\(|benchmark\s*\(|@@version|@@datadir)\b",
            re.IGNORECASE,
        ),
        "Unsafe SQL operation or server configuration probe detected in question.",
    ),
)


def check_user_question(question: str) -> PromptCheckResult:
    """Screen a user question for obvious prompt-injection or unsafe requests."""
    cleaned = (question or "").strip()
    if not cleaned:
        return PromptCheckResult(allowed=False, reason="Please enter a non-empty question.")

    if len(cleaned) > 1000:
        return PromptCheckResult(
            allowed=False,
            reason="Question is too long (maximum 1000 characters).",
        )

    for pattern, reason in BLOCKED_PATTERNS:
        if pattern.search(cleaned):
            return PromptCheckResult(allowed=False, reason=reason)

    return PromptCheckResult(allowed=True)
