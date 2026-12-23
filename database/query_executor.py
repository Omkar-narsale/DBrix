"""Read-only SQL query executor using the existing SQLAlchemy Engine.

Phase 3 hardening:
- Defense-in-depth safety guard inside executor prevents unsafe/multi-statement
  execution even if a caller forgets to validate beforehand
- Tracks execution duration in milliseconds (`execution_duration_ms`)
- Applies per-session MySQL query execution timeout (`max_execution_time`)
- Caps returned rows (`max_rows`) and reports truncation clearly
- Always rolls back instead of committing
- Redacts passwords and internal host/connection details from error messages
"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError

from database.connection import DatabaseConfig
from database.sql_validator import analyze_and_validate_sql


@dataclass
class QueryExecutionResult:
    """Structured result returned after executing a validated SQL query."""

    success: bool
    columns: List[str] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_duration_ms: float = 0.0
    error: Optional[str] = None


_URL_CREDENTIAL_RE = re.compile(r"mysql\+pymysql://[^\s'\"]+", flags=re.IGNORECASE)
_HOST_DETAIL_RE = re.compile(r"on\s+'[^']+'@'[^']+'", flags=re.IGNORECASE)


def _sanitize_error(error: Exception, config: Optional[DatabaseConfig]) -> str:
    """Remove database passwords, URLs, and internal account details from errors."""
    message = str(error)
    if config and config.password:
        message = message.replace(config.password, "***")
    if config and config.user:
        message = message.replace(f"'{config.user}'@'", "'***'@'")
    message = _URL_CREDENTIAL_RE.sub("mysql+pymysql://***", message)
    message = _HOST_DETAIL_RE.sub("on '***'@'***'", message)
    # Collapse multi-line SQLAlchemy background details to keep error output safe & clean.
    first_line = message.splitlines()[0].strip() if message else "Unknown database error."
    return first_line


def execute_read_only_query(
    engine: Engine,
    validated_sql: str,
    params: Optional[Dict[str, Any]] = None,
    timeout_seconds: int = 10,
    max_rows: int = 100,
    config: Optional[DatabaseConfig] = None,
) -> QueryExecutionResult:
    """Execute a pre-validated read-only SELECT query against MySQL."""
    # Defense-in-depth: refuse unsafe or multi-statement SQL even if called directly.
    safety_check = analyze_and_validate_sql(validated_sql)
    if not safety_check.is_valid:
        return QueryExecutionResult(
            success=False,
            error=f"Execution blocked by safety guard: {safety_check.error}",
        )

    safe_sql = safety_check.sanitized_sql
    timeout_ms = max(1, int(timeout_seconds)) * 1000
    row_limit = max(1, int(max_rows))
    timeout_applied = False
    start_time = time.perf_counter()

    try:
        with engine.connect() as connection:
            try:
                connection.execute(
                    text("SET SESSION max_execution_time = :timeout_ms"),
                    {"timeout_ms": timeout_ms},
                )
                timeout_applied = True
            except SQLAlchemyError:
                # Some MySQL-compatible servers or restricted accounts may not
                # allow session variable updates; continue with rollback-only mode.
                connection.rollback()

            try:
                result = connection.execute(text(safe_sql), params or {})
                columns = list(result.keys())
                # Fetch row_limit + 1 to detect whether additional rows exist.
                fetched = result.fetchmany(row_limit + 1)
                truncated = len(fetched) > row_limit
                if truncated:
                    fetched = fetched[:row_limit]

                rows = [dict(zip(columns, row)) for row in fetched]
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return QueryExecutionResult(
                    success=True,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    truncated=truncated,
                    execution_duration_ms=elapsed_ms,
                )
            finally:
                # Always roll back to reinforce read-only behavior.
                connection.rollback()
                if timeout_applied:
                    try:
                        connection.execute(text("SET SESSION max_execution_time = 0"))
                        connection.rollback()
                    except SQLAlchemyError:
                        pass

    except ProgrammingError as exc:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = _sanitize_error(exc.orig or exc, config)
        return QueryExecutionResult(
            success=False,
            execution_duration_ms=elapsed_ms,
            error=f"SQL error: {safe_msg}",
        )
    except OperationalError as exc:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = _sanitize_error(exc.orig or exc, config)
        return QueryExecutionResult(
            success=False,
            execution_duration_ms=elapsed_ms,
            error=f"Database error: {safe_msg}",
        )
    except SQLAlchemyError as exc:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = _sanitize_error(exc, config)
        return QueryExecutionResult(
            success=False,
            execution_duration_ms=elapsed_ms,
            error=f"Query failed: {safe_msg}",
        )
