"""Schema-aware SQL validation using output/schema.json and SQLGlot scopes.

Validates:
- Database schema allowlist (blocks mysql, information_schema, performance_schema, sys, etc.)
- Referenced tables exist in schema.json
- Referenced columns exist (correctly handling table aliases, SELECT aliases,
  subqueries, CTEs, qualified and unqualified columns)
- Explicit JOIN ... ON conditions match known foreign-key relationships (emits
  warnings when a JOIN uses an unexpected column pair)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope


SYSTEM_SCHEMAS = {
    "mysql",
    "information_schema",
    "performance_schema",
    "sys",
}


@dataclass
class SchemaValidationResult:
    """Structured result from checking a parsed SQL AST against schema.json."""

    is_valid: bool
    referenced_tables: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _build_schema_lookup(
    schema_data: Dict[str, Any],
) -> Tuple[str, Dict[str, Set[str]], Set[Tuple[str, str, str, str]]]:
    """Build lowercase lookup structures from schema.json for fast validation.

    Returns:
        (database_name_lower, table_to_columns, fk_pairs)
        where fk_pairs contains undirected pairs:
        (table_a, col_a, table_b, col_b)
    """
    db_name = str(schema_data.get("database_name", "")).strip().lower()
    tables_raw = schema_data.get("tables", {})

    table_columns: Dict[str, Set[str]] = {}
    fk_pairs: Set[Tuple[str, str, str, str]] = set()

    for table_name, table_info in tables_raw.items():
        tbl_lower = table_name.lower()
        cols = {
            str(col["name"]).lower()
            for col in table_info.get("columns", [])
            if "name" in col
        }
        table_columns[tbl_lower] = cols

        for fk in table_info.get("foreign_keys", []):
            src_cols = fk.get("columns") or []
            ref_table = (fk.get("referred_table") or "").lower()
            ref_cols = fk.get("referred_columns") or []
            if ref_table and len(src_cols) == len(ref_cols):
                for sc, rc in zip(src_cols, ref_cols):
                    a = (tbl_lower, sc.lower(), ref_table, rc.lower())
                    b = (ref_table, rc.lower(), tbl_lower, sc.lower())
                    fk_pairs.add(a)
                    fk_pairs.add(b)

    return db_name, table_columns, fk_pairs


def _resolve_scope_alias_map(
    scope: Scope,
    table_columns: Dict[str, Set[str]],
) -> Tuple[Dict[str, Optional[str]], Dict[str, Optional[Set[str]]]]:
    """Map each source alias visible in `scope` to (real_table_name, column_set).

    - Real tables map to `(table_name_lower, real_columns)`.
    - Subqueries/CTEs map to `(None, inferred_output_columns_or_None)`.
      If a derived source uses `SELECT *` or cannot be statically inferred,
      its column set is `None` (meaning skip strict rejection on that source
      to avoid false positives).
    """
    alias_to_table: Dict[str, Optional[str]] = {}
    alias_to_cols: Dict[str, Optional[Set[str]]] = {}

    for alias, source in scope.sources.items():
        alias_lower = alias.lower()
        if isinstance(source, exp.Table):
            tbl_lower = source.name.lower()
            alias_to_table[alias_lower] = tbl_lower
            alias_to_cols[alias_lower] = table_columns.get(tbl_lower)
        elif isinstance(source, Scope):
            alias_to_table[alias_lower] = None
            inferred: Set[str] = set()
            has_wildcard = False
            expr = source.expression
            if isinstance(expr, exp.Select):
                for proj in expr.expressions:
                    if isinstance(proj, exp.Star):
                        has_wildcard = True
                        break
                    if isinstance(proj, exp.Column) and proj.is_star:
                        has_wildcard = True
                        break
                    output_name = proj.alias_or_name
                    if output_name:
                        inferred.add(output_name.lower())
            alias_to_cols[alias_lower] = None if (has_wildcard or not inferred) else inferred
        else:
            alias_to_table[alias_lower] = None
            alias_to_cols[alias_lower] = None

    return alias_to_table, alias_to_cols


def _collect_output_aliases(scope: Scope) -> Set[str]:
    """Return lowercase column aliases declared in the SELECT list of `scope`."""
    aliases: Set[str] = set()
    expr = scope.expression
    if isinstance(expr, exp.Select):
        for proj in expr.expressions:
            if isinstance(proj, exp.Alias) and proj.alias:
                aliases.add(proj.alias.lower())
    return aliases


def _check_join_relationships(
    scope: Scope,
    alias_to_table: Dict[str, Optional[str]],
    fk_pairs: Set[Tuple[str, str, str, str]],
    warnings: List[str],
) -> None:
    """Emit warnings when explicit JOIN ON equality pairs don't match known FKs."""
    if not fk_pairs:
        return

    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return

    for join in expr.args.get("joins") or []:
        on_clause = join.args.get("on")
        if not on_clause:
            continue

        for eq in on_clause.find_all(exp.EQ):
            left, right = eq.this, eq.expression
            if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
                continue
            if not (left.table and right.table):
                continue

            lt = alias_to_table.get(left.table.lower())
            rt = alias_to_table.get(right.table.lower())
            if not lt or not rt:
                continue  # Skip CTEs or derived subqueries

            lc = left.name.lower()
            rc = right.name.lower()
            if (lt, lc, rt, rc) not in fk_pairs:
                warnings.append(
                    f"JOIN condition '{lt}.{lc} = {rt}.{rc}' does not match a "
                    "declared foreign-key relationship in schema.json."
                )


def _validate_scope_columns(
    scope: Scope,
    table_columns: Dict[str, Set[str]],
    errors: List[str],
    parent_aliases: Optional[Dict[str, Optional[Set[str]]]] = None,
) -> None:
    """Recursively validate all columns referenced within `scope` and child scopes."""
    alias_to_table, alias_to_cols = _resolve_scope_alias_map(scope, table_columns)
    output_aliases = _collect_output_aliases(scope)

    # Combine visible aliases with outer-scope aliases for correlated subqueries.
    visible_alias_cols: Dict[str, Optional[Set[str]]] = dict(parent_aliases or {})
    visible_alias_cols.update(alias_to_cols)

    # Build combined set of known unqualified columns for this scope.
    has_unknown_source = any(cols is None for cols in alias_to_cols.values())
    unqualified_allowed: Set[str] = set()
    for cols in alias_to_cols.values():
        if cols:
            unqualified_allowed.update(cols)

    # Also include outer-scope columns for correlated subqueries.
    parent_has_unknown = any(cols is None for cols in (parent_aliases or {}).values())
    for cols in (parent_aliases or {}).values():
        if cols:
            unqualified_allowed.update(cols)

    # Clauses where SELECT output aliases (e.g. `total_spending`) may be referenced.
    alias_allowed_clauses = (exp.Group, exp.Order, exp.Having)

    for col in scope.columns:
        if col.is_star:
            continue

        # SQLGlot's `scope.columns` can include columns belonging to nested subqueries.
        # Validate each column strictly inside its own nearest SELECT scope.
        nearest_select = col.find_ancestor(exp.Select)
        if isinstance(scope.expression, exp.Select) and nearest_select is not scope.expression:
            continue

        col_name = (col.name or "").strip()
        if not col_name:
            continue
        col_lower = col_name.lower()
        table_qualifier = (col.table or "").strip().lower()

        if table_qualifier:
            if table_qualifier not in visible_alias_cols:
                errors.append(
                    f"Unknown table or alias '{col.table}' referenced in column '{col.sql()}'."
                )
                continue

            allowed_cols = visible_alias_cols[table_qualifier]
            if allowed_cols is not None and col_lower not in allowed_cols:
                real_tbl = alias_to_table.get(table_qualifier) or col.table
                errors.append(
                    f"Column '{col_name}' does not exist in table '{real_tbl}'."
                )
        else:
            # Allow SELECT output aliases in GROUP BY / ORDER BY / HAVING.
            in_alias_clause = col.find_ancestor(*alias_allowed_clauses) is not None
            if in_alias_clause and col_lower in output_aliases:
                continue

            if col_lower in unqualified_allowed:
                continue

            if has_unknown_source or parent_has_unknown:
                continue

            if scope.sources:
                errors.append(
                    f"Column '{col_name}' does not exist in any referenced table."
                )

    # Non-correlated child scopes (CTEs, derived tables, set ops) use their own alias visibility.
    for independent_scope in (
        list(scope.cte_scopes)
        + list(scope.derived_table_scopes)
        + list(scope.table_scopes)
        + list(scope.set_operation_scopes)
        + list(scope.udtf_scopes)
    ):
        _validate_scope_columns(
            scope=independent_scope,
            table_columns=table_columns,
            errors=errors,
            parent_aliases=None,
        )

    # Correlated subqueries can reference outer-scope table aliases.
    for subquery_scope in scope.subquery_scopes:
        _validate_scope_columns(
            scope=subquery_scope,
            table_columns=table_columns,
            errors=errors,
            parent_aliases=visible_alias_cols,
        )


def validate_sql_against_schema(
    statement: exp.Expression,
    schema_data: Dict[str, Any],
) -> SchemaValidationResult:
    """Validate tables, schemas, columns, aliases, and JOINs against schema.json."""
    expected_db, table_columns, fk_pairs = _build_schema_lookup(schema_data)
    errors: List[str] = []
    warnings: List[str] = []
    referenced_tables: Set[str] = set()

    cte_names = {cte.alias.lower() for cte in statement.find_all(exp.CTE) if cte.alias}

    # 1. Validate database schema names and table allowlist.
    for table in statement.find_all(exp.Table):
        table_name = (table.name or "").strip()
        table_db = (table.db or "").strip()
        table_catalog = (table.catalog or "").strip()

        if table_catalog:
            errors.append(
                f"Access to external catalog '{table_catalog}' is not allowed."
            )
            continue

        if table_db:
            db_lower = table_db.lower()
            if db_lower in SYSTEM_SCHEMAS:
                errors.append(
                    f"Access to system database '{table_db}' is strictly forbidden."
                )
                continue
            if expected_db and db_lower != expected_db:
                errors.append(
                    f"Access to database '{table_db}' is not allowed. "
                    f"Only '{schema_data.get('database_name')}' is permitted."
                )
                continue

        if not table_name:
            continue

        if table_name.lower() in cte_names:
            continue

        if table_name.lower() not in table_columns:
            errors.append(
                f"Table '{table_name}' does not exist in database "
                f"'{schema_data.get('database_name')}'."
            )
        else:
            referenced_tables.add(table_name.lower())

    if errors:
        return SchemaValidationResult(
            is_valid=False,
            referenced_tables=sorted(referenced_tables),
            errors=errors,
            warnings=warnings,
        )

    # 2. Scope-based column, alias, and JOIN relationship checks.
    root_scope = build_scope(statement)
    if root_scope is not None:
        _validate_scope_columns(
            scope=root_scope,
            table_columns=table_columns,
            errors=errors,
        )

        # Check JOIN relationships on every scope in the query.
        for scope in root_scope.traverse():
            alias_to_table, _ = _resolve_scope_alias_map(scope, table_columns)
            _check_join_relationships(scope, alias_to_table, fk_pairs, warnings)

    return SchemaValidationResult(
        is_valid=len(errors) == 0,
        referenced_tables=sorted(referenced_tables),
        errors=errors,
        warnings=warnings,
    )
