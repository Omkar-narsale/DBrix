"""Safe structured audit logging for DBrix.

Logs query metadata (question, generated SQL, validation status, execution
status, duration, row count) as JSON lines in `logs/dbrix.log`.

Security rules:
- Never logs API keys (e.g. Groq `gsk_...` keys) or database passwords.
- Never logs returned table rows or sensitive customer data.
- Applies regex redaction as an extra defense-in-depth filter.
"""

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
from typing import Any, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_FILE = PROJECT_ROOT / "logs" / "dbrix.log"

# Patterns to redact secrets or emails if they ever appear in questions/errors.
_SECRET_PATTERNS = (
    (re.compile(r"gsk_[A-Za-z0-9_-]{10,}"), "***REDACTED_API_KEY***"),
    (
        re.compile(r"(?i)(password|passwd|pwd|api[_-]?key)\s*[:=]\s*['\"]?[^\s'\";,]+"),
        r"\1=***",
    ),
    (
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "***REDACTED_EMAIL***",
    ),
)


def redact_secrets(text: Optional[str], extra_secrets: Optional[List[str]] = None) -> str:
    """Mask known secrets, API key patterns, passwords, and emails from log text."""
    if not text:
        return ""
    sanitized = str(text)
    if extra_secrets:
        for secret in extra_secrets:
            if secret:
                sanitized = sanitized.replace(secret, "***")
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class _RedactingFilter(logging.Filter):
    """Logging filter that guarantees secrets are scrubbed before disk write."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        return True


def get_audit_logger(log_file: Path = DEFAULT_LOG_FILE) -> logging.Logger:
    """Return a singleton rotating-file logger for DBrix audit events."""
    logger = logging.getLogger("dbrix.audit")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(_RedactingFilter())
    logger.addHandler(handler)
    return logger


def log_query_event(
    *,
    question: str,
    generated_sql: Optional[str] = None,
    validation_status: str,
    validation_reason: Optional[str] = None,
    execution_status: str = "skipped",
    execution_duration_ms: Optional[float] = None,
    row_count: Optional[int] = None,
    result_warnings: Optional[List[str]] = None,
    normalized_question: Optional[str] = None,
    search_status: Optional[str] = None,
    extra_secrets: Optional[List[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    """Write one sanitized JSON audit line for a processed DBrix query.

    Never accepts or stores returned row values or credentials.
    """
    audit_logger = logger or get_audit_logger()

    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": redact_secrets(question, extra_secrets),
        "normalized_question": redact_secrets(normalized_question, extra_secrets)
        if normalized_question
        else None,
        "search_status": search_status,
        "generated_sql": redact_secrets(generated_sql, extra_secrets)
        if generated_sql
        else None,
        "validation_status": validation_status,
        "validation_reason": redact_secrets(validation_reason, extra_secrets)
        if validation_reason
        else None,
        "execution_status": execution_status,
        "execution_duration_ms": (
            round(execution_duration_ms, 2)
            if execution_duration_ms is not None
            else None
        ),
        "row_count": row_count,
        "result_warnings": [
            redact_secrets(w, extra_secrets) for w in (result_warnings or [])
        ],
    }

    audit_logger.info(json.dumps(payload, ensure_ascii=False))
    return payload
