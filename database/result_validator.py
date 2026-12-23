"""Independent post-execution result validator for DBrix.

Kept strictly separate from SQL validation (`sql_validator.py`) and schema
validation (`schema_validator.py`).

Checks executed results for:
- Execution failure status
- Empty result sets (informative warning, never fabricates rows)
- Invalid numeric values (NaN, Infinity, -Infinity)
- Null/missing values in aggregate outputs (warns without inventing numbers)
- Structure alignment with the expected SELECT projection count
- Truncation warnings when row limits may make results incomplete
"""

from dataclasses import dataclass, field
from decimal import Decimal
import math
from typing import Any, List, Optional, Set

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from database.query_executor import QueryExecutionResult


AGGREGATE_FUNC_TYPES = tuple(
    cls
    for cls in (
        getattr(exp, "Sum", None),
        getattr(exp, "Avg", None),
        getattr(exp, "Count", None),
        getattr(exp, "Min", None),
        getattr(exp, "Max", None),
    )
    if cls is not None
)


@dataclass
class ResultValidationReport:
    """Structured outcome from validating query results."""

    is_valid: bool
    is_empty: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    summary: str = ""


def _inspect_expected_select_shape(
    validated_sql: str,
) -> tuple[Optional[int], bool]:
    """Inspect a validated SELECT AST to find (expected_column_count, is_aggregate).

    Returns `(None, is_aggregate)` if the SELECT contains `*` or `table.*`,
    because exact column count depends on the live table schema.
    """
    try:
        statement = sqlglot.parse_one(validated_sql, read="mysql")
    except ParseError:
        return None, False

    if not isinstance(statement, exp.Select):
        return None, bool(AGGREGATE_FUNC_TYPES and any(statement.find_all(AGGREGATE_FUNC_TYPES)))

    has_wildcard = any(
        isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and proj.is_star)
        for proj in statement.expressions
    )
    expected_count = None if has_wildcard else len(statement.expressions)
    is_aggregate = bool(
        AGGREGATE_FUNC_TYPES
        and any(proj.find(*AGGREGATE_FUNC_TYPES) for proj in statement.expressions)
    )
    return expected_count, is_aggregate


def _is_invalid_numeric(value: Any) -> bool:
    """Return True if a numeric value is NaN or infinite."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isnan(value) or math.isinf(value)
    if isinstance(value, Decimal):
        return value.is_nan() or value.is_infinite()
    return False


def validate_query_result(
    result: QueryExecutionResult,
    validated_sql: str,
    max_rows: int = 100,
) -> ResultValidationReport:
    """Validate executed query output without ever inventing or altering data."""
    if not result.success:
        return ResultValidationReport(
            is_valid=False,
            is_empty=True,
            errors=[result.error or "Query execution failed."],
            summary="Execution failed.",
        )

    warnings: List[str] = []
    errors: List[str] = []

    expected_col_count, is_aggregate = _inspect_expected_select_shape(validated_sql)

    # 1. Check structural match against SELECT projections.
    if expected_col_count is not None and len(result.columns) != expected_col_count:
        errors.append(
            f"Column count mismatch: expected {expected_col_count} columns "
            f"from query, got {len(result.columns)}."
        )

    if len(result.rows) != result.row_count:
        errors.append(
            f"Row count inconsistency: row_count={result.row_count} does not "
            f"match actual row list length ({len(result.rows)})."
        )

    expected_key_set: Set[str] = set(result.columns)
    for row_idx, row in enumerate(result.rows, start=1):
        if set(row.keys()) != expected_key_set:
            errors.append(
                f"Row {row_idx} structure does not match result columns."
            )
            break

    # 2. Check for empty results (valid query, zero rows).
    is_empty = result.row_count == 0
    if is_empty:
        warnings.append(
            "Query succeeded, but returned no matching rows."
        )

    # 3. Check numeric integrity (NaN / Infinity) and NULL aggregates.
    invalid_numeric_cols: Set[str] = set()
    null_aggregate_cols: Set[str] = set()

    for row in result.rows:
        for col, value in row.items():
            if _is_invalid_numeric(value):
                invalid_numeric_cols.add(col)
            if value is None and is_aggregate:
                null_aggregate_cols.add(col)

    for col in sorted(invalid_numeric_cols):
        errors.append(
            f"Invalid numeric value (NaN or Infinity) detected in column '{col}'."
        )

    for col in sorted(null_aggregate_cols):
        warnings.append(
            f"Aggregate output column '{col}' contains NULL (likely no matching rows "
            "for that group). Value left as NULL without inventing data."
        )

    # 4. Warn if results were truncated by the row limit.
    if result.truncated:
        warnings.append(
            f"Results were capped at {max_rows} rows and may be incomplete. "
            "Add a filter or aggregation to view exact totals."
        )

    is_valid = len(errors) == 0
    if not is_valid:
        summary = "Result validation failed."
    elif is_empty:
        summary = "Valid empty result."
    elif warnings:
        summary = f"Verified with {len(warnings)} warning(s)."
    else:
        summary = "Results verified successfully."

    return ResultValidationReport(
        is_valid=is_valid,
        is_empty=is_empty,
        warnings=warnings,
        errors=errors,
        summary=summary,
    )
