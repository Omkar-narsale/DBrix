"""Programmatic advanced read-only SQL validator powered by SQLGlot.

Phase 3 strengthens Phase 2 validation with:
- Structured validation results (errors + warnings + parsed AST)
- MySQL conditional comment blocking (/*! ... */)
- Dangerous function and system-variable/config probing protection
- Expensive query guards (CROSS JOIN / Cartesian joins, join count, nesting depth)
- Strict single-statement read-only enforcement (SELECT / CTE / UNION / INTERSECT / EXCEPT)

Schema-specific checks (tables, columns, aliases, JOIN relationships) live in
`database/schema_validator.py` so syntax/safety validation and schema validation
remain cleanly separated.
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Set, Tuple, Type

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLValidationError(Exception):
    """Raised when generated SQL violates DBrix's read-only safety rules."""


@dataclass
class SQLValidationResult:
    """Structured outcome of parsing and safety-checking a SQL statement."""

    is_valid: bool
    sanitized_sql: str = ""
    statement_type: str = ""
    parsed_ast: Optional[exp.Expression] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _collect_exp_types(type_names: Tuple[str, ...]) -> Tuple[Type[exp.Expression], ...]:
    """Safely look up SQLGlot expression classes across SQLGlot versions."""
    found = []
    for name in type_names:
        cls = getattr(exp, name, None)
        if isinstance(cls, type) and issubclass(cls, exp.Expression):
            found.append(cls)
    return tuple(found)


# Only these root statement types are permitted.
ALLOWED_ROOT_TYPES = _collect_exp_types(("Select", "Union", "Intersect", "Except"))

# Any occurrence of these expression types anywhere in the AST is rejected.
FORBIDDEN_NODE_TYPES = _collect_exp_types(
    (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "AlterTable",
        "AlterColumn",
        "Create",
        "TruncateTable",
        "Truncate",
        "Grant",
        "Revoke",
        "Command",
        "Set",
        "SetItem",
        "Use",
        "Merge",
        "Replace",
        "LoadData",
        "Lock",
        "Unlock",
        "Into",
        "Pragma",
        "Copy",
        "Call",
        "Execute",
        "Analyze",
        "Optimize",
        "Commit",
        "Rollback",
        "Transaction",
        "Savepoint",
        "Kill",
        "Show",
        "Describe",
    )
)

# MySQL functions that cause side effects, DoS, or leak DB/server config.
FORBIDDEN_FUNCTIONS = {
    "sleep",
    "benchmark",
    "load_file",
    "get_lock",
    "release_lock",
    "release_all_locks",
    "is_free_lock",
    "is_used_lock",
    "master_pos_wait",
    "sys_exec",
    "sys_eval",
    "user",
    "current_user",
    "session_user",
    "system_user",
    "version",
    "currentversion",
    "current_version",
    "currentuser",
    "currentschema",
    "database",
    "schema",
    "connection_id",
}

# Pre-parse patterns for MySQL-specific syntax tricks that bypass naive parsers.
MYSQL_CONDITIONAL_COMMENT_RE = re.compile(r"/\*!")
INTO_FILE_RE = re.compile(r"\bINTO\s+(OUTFILE|DUMPFILE)\b", flags=re.IGNORECASE)
SYSTEM_VAR_RE = re.compile(r"@@[A-Za-z_][A-Za-z0-9_.]*")
STACKED_QUERY_COMMENT_RE = re.compile(r";\s*(--|#|/\*)")

# Cost-control defaults to prevent excessively expensive queries.
MAX_JOIN_COUNT = 6
MAX_NESTING_DEPTH = 5


def _strip_single_quoted_strings(sql: str) -> str:
    """Mask string literal contents so literal text isn't mistaken for SQL syntax.

    For example, a legitimate filter like WHERE note = 'SELECT @@version' should
    not falsely trip system-variable or comment regex checks.
    """
    return re.sub(r"'(?:\\.|''|[^'\\])*'", "''", sql)


def _check_pre_parse_guards(sql: str) -> None:
    """Block obfuscated MySQL tricks before passing SQL to SQLGlot."""
    if MYSQL_CONDITIONAL_COMMENT_RE.search(sql):
        raise SQLValidationError(
            "MySQL executable comments (/*! ... */) are not allowed."
        )

    unquoted = _strip_single_quoted_strings(sql)

    if INTO_FILE_RE.search(unquoted):
        raise SQLValidationError(
            "SELECT ... INTO OUTFILE / DUMPFILE statements are not allowed."
        )

    if SYSTEM_VAR_RE.search(unquoted):
        raise SQLValidationError(
            "Reading MySQL system variables (@@...) is not allowed."
        )

    if STACKED_QUERY_COMMENT_RE.search(unquoted):
        raise SQLValidationError(
            "Suspicious semicolon followed by a SQL comment is not allowed."
        )


def _max_select_depth(node: exp.Expression, current_depth: int = 0) -> int:
    """Measure nesting depth of SELECT/CTE/Subquery nodes."""
    is_select_scope = isinstance(node, (exp.Select, exp.Subquery, exp.CTE))
    next_depth = current_depth + 1 if is_select_scope else current_depth
    max_found = next_depth
    for child in node.iter_expressions():
        child_depth = _max_select_depth(child, next_depth)
        if child_depth > max_found:
            max_found = child_depth
    return max_found


def _check_query_complexity(statement: exp.Expression, warnings: List[str]) -> None:
    """Reject excessively expensive queries (Cartesian joins, huge nesting/JOINs)."""
    join_nodes = list(statement.find_all(exp.Join))
    if len(join_nodes) > MAX_JOIN_COUNT:
        raise SQLValidationError(
            f"Query exceeds the maximum allowed number of JOINs ({MAX_JOIN_COUNT})."
        )

    for join in join_nodes:
        join_kind = (join.args.get("kind") or "").upper()
        has_condition = bool(join.args.get("on")) or bool(join.args.get("using"))
        is_natural = join_kind == "NATURAL"

        if join_kind == "CROSS":
            raise SQLValidationError(
                "CROSS JOIN queries are blocked to prevent expensive Cartesian products."
            )

        # Bare JOIN without ON / USING / NATURAL produces a Cartesian product.
        if not has_condition and not is_natural:
            # Implicit comma joins (JOIN with no explicit side/kind) may still filter in WHERE.
            join_side = (join.args.get("side") or "").upper()
            if join_side or join_kind:
                raise SQLValidationError(
                    "JOIN without an ON or USING condition is not allowed."
                )
            warnings.append(
                "Implicit comma join detected without an explicit ON condition; "
                "verify join criteria carefully."
            )

    depth = _max_select_depth(statement)
    if depth > MAX_NESTING_DEPTH:
        raise SQLValidationError(
            f"Query nesting depth ({depth}) exceeds the maximum allowed ({MAX_NESTING_DEPTH})."
        )


def _check_forbidden_nodes_and_functions(statement: exp.Expression) -> None:
    """Walk the full AST to catch nested unsafe statements, locks, or functions."""
    for node in statement.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            raise SQLValidationError(
                f"Forbidden SQL operation '{node.key.upper()}' detected. "
                "Only read-only SELECT queries are allowed."
            )

        if isinstance(node, exp.Select):
            if node.args.get("into"):
                raise SQLValidationError(
                    "SELECT ... INTO statements are not allowed."
                )
            if node.args.get("locks"):
                raise SQLValidationError(
                    "Locking SELECT clauses (e.g. FOR UPDATE) are not allowed."
                )

        if isinstance(node, exp.Anonymous):
            func_name = (node.name or "").lower()
            if func_name in FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(
                    f"Forbidden SQL function '{func_name}' is not allowed."
                )
        elif isinstance(node, exp.Func):
            func_key = (node.key or "").lower()
            # SQLGlot parses `USER()`, `DATABASE()`, `CURRENT_USER()` as built-in Func nodes.
            func_sql_name = (node.sql_name() or "").lower() if hasattr(node, "sql_name") else ""
            if func_key in FORBIDDEN_FUNCTIONS or func_sql_name in FORBIDDEN_FUNCTIONS:
                blocked = func_sql_name if func_sql_name in FORBIDDEN_FUNCTIONS else func_key
                raise SQLValidationError(
                    f"Forbidden SQL function '{blocked}' is not allowed."
                )


def _collect_cte_names(statement: exp.Expression) -> Set[str]:
    """Return lowercase names of CTEs defined inside WITH clauses."""
    return {cte.alias.lower() for cte in statement.find_all(exp.CTE) if cte.alias}


def _validate_referenced_tables_basic(
    statement: exp.Expression,
    allowed_tables: Set[str],
    database_name: Optional[str] = None,
) -> None:
    """Optional table allowlist check kept for backward compatibility."""
    cte_names = _collect_cte_names(statement)
    allowed_lower = {name.lower() for name in allowed_tables}
    expected_db = database_name.lower() if database_name else None

    for table in statement.find_all(exp.Table):
        table_name = (table.name or "").strip()
        table_db = (table.db or "").strip()

        if table_db and expected_db and table_db.lower() != expected_db:
            raise SQLValidationError(
                f"Access to external schema '{table_db}' is not allowed."
            )
        if table_db and not expected_db:
            raise SQLValidationError(
                f"Cross-schema reference '{table_db}.{table_name}' is not allowed."
            )

        if not table_name or table_name.lower() in cte_names:
            continue

        if table_name.lower() not in allowed_lower:
            raise SQLValidationError(
                f"Table '{table_name}' is not in the discovered database schema."
            )


def analyze_and_validate_sql(
    sql: str,
    allowed_tables: Optional[Set[str]] = None,
    database_name: Optional[str] = None,
) -> SQLValidationResult:
    """Parse and run advanced read-only safety validation, returning a structured report."""
    cleaned = (sql or "").strip()
    if not cleaned:
        return SQLValidationResult(is_valid=False, error="Generated SQL is empty.")

    try:
        _check_pre_parse_guards(cleaned)
    except SQLValidationError as exc:
        return SQLValidationResult(is_valid=False, error=str(exc))

    try:
        parsed_statements = sqlglot.parse(cleaned, read="mysql")
    except ParseError as exc:
        return SQLValidationResult(
            is_valid=False,
            error=f"Generated SQL has invalid MySQL syntax: {exc}",
        )

    non_empty_statements = [stmt for stmt in parsed_statements if stmt is not None]
    if len(non_empty_statements) == 0:
        return SQLValidationResult(
            is_valid=False, error="No executable SQL statement was found."
        )
    if len(non_empty_statements) > 1:
        return SQLValidationResult(
            is_valid=False,
            error="Multiple SQL statements detected. Only a single SELECT statement is allowed.",
        )

    statement = non_empty_statements[0]
    stmt_type = statement.key.upper()

    if not isinstance(statement, ALLOWED_ROOT_TYPES):
        return SQLValidationResult(
            is_valid=False,
            statement_type=stmt_type,
            error=(
                f"Unsafe or unsupported SQL statement type '{stmt_type}'. "
                "Only read-only SELECT queries are allowed."
            ),
        )

    warnings: List[str] = []
    try:
        _check_forbidden_nodes_and_functions(statement)
        _check_query_complexity(statement, warnings)
        if allowed_tables is not None:
            _validate_referenced_tables_basic(
                statement=statement,
                allowed_tables=allowed_tables,
                database_name=database_name,
            )
    except SQLValidationError as exc:
        return SQLValidationResult(
            is_valid=False,
            statement_type=stmt_type,
            error=str(exc),
        )

    sanitized_sql = cleaned.rstrip(";").strip()
    return SQLValidationResult(
        is_valid=True,
        sanitized_sql=sanitized_sql,
        statement_type=stmt_type,
        parsed_ast=statement,
        warnings=warnings,
    )


def validate_read_only_sql(
    sql: str,
    allowed_tables: Optional[Set[str]] = None,
    database_name: Optional[str] = None,
) -> str:
    """Backward-compatible wrapper that returns sanitized SQL or raises SQLValidationError."""
    result = analyze_and_validate_sql(
        sql=sql,
        allowed_tables=allowed_tables,
        database_name=database_name,
    )
    if not result.is_valid:
        raise SQLValidationError(result.error or "SQL validation failed.")
    return result.sanitized_sql
