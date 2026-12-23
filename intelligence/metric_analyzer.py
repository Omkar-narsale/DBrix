"""Schema-driven business metric calculations for DBrix Phase 5.

Zero hardcoded column/table assumptions:
- Inspects `output/schema.json` (tables, column types, PKs, FKs) to discover
  which tables/columns represent orders, order dates, revenue line items,
  products, categories, customers, regions/cities, and order statuses.
- Records every assumption explicitly so findings stay transparent.
- Every generated SQL query MUST pass Phase 3 SQLGlot validation, schema
  validation, and read-only execution before returning results.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import Engine

from database.connection import DatabaseConfig
from database.query_executor import QueryExecutionResult, execute_read_only_query
from database.schema_validator import validate_sql_against_schema
from database.sql_validator import analyze_and_validate_sql


@dataclass
class MetricQueryOutcome:
    """Result + audit metadata from running one validated analytical query."""

    metric_name: str
    sql: str
    result: QueryExecutionResult
    cached: bool = False
    validation_error: Optional[str] = None


@dataclass
class SchemaRoles:
    """Dynamically discovered semantic roles mapped from `output/schema.json`."""

    database_name: str
    order_table: Optional[str] = None
    order_id_col: Optional[str] = None
    order_date_col: Optional[str] = None
    order_status_col: Optional[str] = None
    order_customer_fk: Optional[str] = None

    line_item_table: Optional[str] = None
    line_item_order_fk: Optional[str] = None
    line_item_product_fk: Optional[str] = None
    quantity_col: Optional[str] = None
    unit_price_col: Optional[str] = None
    direct_amount_col: Optional[str] = None

    product_table: Optional[str] = None
    product_id_col: Optional[str] = None
    product_name_col: Optional[str] = None
    category_col: Optional[str] = None

    customer_table: Optional[str] = None
    customer_id_col: Optional[str] = None
    customer_name_col: Optional[str] = None
    region_col: Optional[str] = None
    region_is_city_proxy: bool = False

    fk_graph: Dict[str, List[Tuple[str, str, str]]] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)

    def has_revenue_support(self) -> bool:
        return bool(
            (self.line_item_table and self.quantity_col and self.unit_price_col)
            or (self.line_item_table and self.direct_amount_col)
            or (self.order_table and self.direct_amount_col)
        )

    def revenue_expr(self, line_alias: str = "oi", order_alias: str = "o") -> str:
        if self.line_item_table and self.quantity_col and self.unit_price_col:
            return f"{line_alias}.{self.quantity_col} * {line_alias}.{self.unit_price_col}"
        if self.line_item_table and self.direct_amount_col:
            return f"{line_alias}.{self.direct_amount_col}"
        if self.order_table and self.direct_amount_col:
            return f"{order_alias}.{self.direct_amount_col}"
        raise ValueError("Schema does not expose sufficient columns to compute revenue.")


def _find_col(columns: List[Dict[str, Any]], candidates: Tuple[str, ...], type_hints: Tuple[str, ...] = ()) -> Optional[str]:
    """Find the best matching column name by exact preference, then substring."""
    lower_map = {col["name"].lower(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            if not type_hints or any(t in str(lower_map[cand]["type"]).upper() for t in type_hints):
                return lower_map[cand]["name"]
    for col in columns:
        name_l = col["name"].lower()
        type_u = str(col.get("type", "")).upper()
        if any(cand in name_l for cand in candidates):
            if not type_hints or any(t in type_u for t in type_hints):
                return col["name"]
    return None


def discover_schema_roles(schema_data: Dict[str, Any]) -> SchemaRoles:
    """Derive analytical roles dynamically from `output/schema.json`."""
    tables = schema_data.get("tables", {})
    roles = SchemaRoles(database_name=str(schema_data.get("database_name", "")))

    # Build undirected FK graph: table -> [(neighbor_table, local_col, remote_col)]
    for t in tables:
        roles.fk_graph[t] = []
    for rel in schema_data.get("relationships", []):
        src = rel.get("from_table")
        dst = rel.get("to_table")
        src_cols = rel.get("from_columns") or []
        dst_cols = rel.get("to_columns") or []
        if src in roles.fk_graph and dst in roles.fk_graph and src_cols and dst_cols:
            roles.fk_graph[src].append((dst, src_cols[0], dst_cols[0]))
            roles.fk_graph[dst].append((src, dst_cols[0], src_cols[0]))

    # Detect line-item table (has quantity + price/amount OR links order + product).
    for tbl, info in tables.items():
        cols = info.get("columns", [])
        qty = _find_col(cols, ("quantity", "qty", "units"), ("INT", "DECIMAL", "NUMERIC", "FLOAT", "DOUBLE"))
        uprice = _find_col(cols, ("unit_price", "price", "item_price"), ("DECIMAL", "NUMERIC", "FLOAT", "DOUBLE", "INT"))
        amt = _find_col(cols, ("line_total", "subtotal", "amount", "total_amount", "revenue"), ("DECIMAL", "NUMERIC", "FLOAT", "DOUBLE"))
        if (qty and uprice) or (amt and "item" in tbl.lower()):
            roles.line_item_table = tbl
            roles.quantity_col = qty
            roles.unit_price_col = uprice
            roles.direct_amount_col = amt
            for fk in info.get("foreign_keys", []):
                ref = (fk.get("referred_table") or "").lower()
                src_col = (fk.get("columns") or [None])[0]
                if "order" in ref and src_col:
                    roles.line_item_order_fk = src_col
                if "product" in ref and src_col:
                    roles.line_item_product_fk = src_col
            break

    # Detect orders/transactions table (date column + PK).
    for tbl, info in tables.items():
        if tbl == roles.line_item_table:
            continue
        cols = info.get("columns", [])
        dcol = _find_col(cols, ("order_date", "sale_date", "transaction_date", "created_at", "date"), ("DATE", "TIME"))
        if dcol or "order" in tbl.lower():
            roles.order_table = tbl
            pks = info.get("primary_key") or []
            roles.order_id_col = pks[0] if pks else _find_col(cols, ("order_id", "id"))
            roles.order_date_col = dcol
            roles.order_status_col = _find_col(cols, ("order_status", "status"), ("CHAR", "TEXT", "ENUM"))
            if not roles.line_item_table and not roles.direct_amount_col:
                roles.direct_amount_col = _find_col(cols, ("total_amount", "amount", "revenue", "total"), ("DECIMAL", "NUMERIC", "FLOAT", "DOUBLE"))
            for fk in info.get("foreign_keys", []):
                ref = (fk.get("referred_table") or "").lower()
                if "customer" in ref or "user" in ref or "client" in ref:
                    roles.order_customer_fk = (fk.get("columns") or [None])[0]
            break

    # Detect product table.
    for tbl, info in tables.items():
        if tbl in {roles.order_table, roles.line_item_table}:
            continue
        cols = info.get("columns", [])
        pname = _find_col(cols, ("product_name", "item_name", "title"), ("CHAR", "TEXT"))
        if pname or "product" in tbl.lower():
            roles.product_table = tbl
            pks = info.get("primary_key") or []
            roles.product_id_col = pks[0] if pks else _find_col(cols, ("product_id", "id"))
            roles.product_name_col = pname or _find_col(cols, ("name",), ("CHAR", "TEXT"))
            roles.category_col = _find_col(cols, ("category", "product_category", "department"), ("CHAR", "TEXT"))
            break

    # Detect customer / region table.
    for tbl, info in tables.items():
        if tbl in {roles.order_table, roles.line_item_table, roles.product_table}:
            continue
        cols = info.get("columns", [])
        cname = _find_col(cols, ("customer_name", "client_name", "full_name", "name"), ("CHAR", "TEXT"))
        reg = _find_col(cols, ("region", "territory", "zone", "area", "state"), ("CHAR", "TEXT"))
        city = _find_col(cols, ("city", "location", "town"), ("CHAR", "TEXT"))
        if cname or "customer" in tbl.lower():
            roles.customer_table = tbl
            pks = info.get("primary_key") or []
            roles.customer_id_col = pks[0] if pks else _find_col(cols, ("customer_id", "id"))
            roles.customer_name_col = cname
            if reg:
                roles.region_col = reg
                roles.region_is_city_proxy = False
            elif city:
                roles.region_col = city
                roles.region_is_city_proxy = True
            break

    # Document assumptions transparently.
    if roles.line_item_table and roles.quantity_col and roles.unit_price_col:
        roles.assumptions.append(
            f"Revenue is calculated as SUM({roles.line_item_table}.{roles.quantity_col} * "
            f"{roles.line_item_table}.{roles.unit_price_col})."
        )
    elif roles.direct_amount_col:
        roles.assumptions.append(
            f"Revenue is calculated as SUM({roles.direct_amount_col})."
        )
    if roles.order_status_col:
        roles.assumptions.append(
            f"Totals include all {roles.order_table}.{roles.order_status_col} values unless "
            "explicitly filtered; order status breakdown is checked during investigation."
        )
    if roles.region_is_city_proxy and roles.customer_table and roles.region_col:
        roles.assumptions.append(
            f"No dedicated 'region' column exists; using {roles.customer_table}.{roles.region_col} "
            "as the geographic proxy."
        )
    return roles


def _find_fk_edge(roles: SchemaRoles, src: str, dst: str) -> Optional[Tuple[str, str]]:
    """Return (src_col, dst_col) for a direct FK edge between src and dst."""
    for neighbor, lcol, rcol in roles.fk_graph.get(src, []):
        if neighbor == dst:
            return lcol, rcol
    return None


def _base_revenue_from(roles: SchemaRoles) -> str:
    """Build FROM/JOIN clause connecting orders and line_items using discovered FKs."""
    if roles.line_item_table and roles.order_table:
        edge = _find_fk_edge(roles, roles.order_table, roles.line_item_table)
        if edge:
            o_col, oi_col = edge
            return (
                f"FROM {roles.order_table} o "
                f"JOIN {roles.line_item_table} oi ON o.{o_col} = oi.{oi_col}"
            )
    if roles.line_item_table:
        return f"FROM {roles.line_item_table} oi"
    if roles.order_table:
        return f"FROM {roles.order_table} o"
    raise ValueError("No order or line-item table found in schema.")


def _date_where_clause(
    roles: SchemaRoles,
    start_date: Optional[str],
    end_date: Optional[str],
    order_alias: str = "o",
) -> str:
    if not (roles.order_date_col and start_date and end_date):
        return ""
    return (
        f"WHERE {order_alias}.{roles.order_date_col} >= '{start_date}' "
        f"AND {order_alias}.{roles.order_date_col} <= '{end_date}'"
    )


def safe_pct_change(current: Any, previous: Any) -> Tuple[Optional[float], Optional[str]]:
    """Compute ((current - previous) / previous) * 100 safely.

    Returns (pct_float_or_None, note_or_None). Never divides by zero or invents values.
    """
    if current is None or previous is None:
        return None, "Percentage change unavailable because one period value is NULL/missing."
    cur = Decimal(str(current))
    prev = Decimal(str(previous))
    if prev == 0:
        if cur == 0:
            return 0.0, "Both periods are 0; percentage change is 0.0%."
        return None, "Previous period is 0; percentage change is undefined (zero denominator)."
    pct = float(((cur - prev) / prev) * Decimal("100"))
    return round(pct, 2), None


class MetricAnalyzer:
    """Builds and executes schema-driven, validated, cached analytical SQL queries."""

    def __init__(
        self,
        engine: Engine,
        schema_data: Dict[str, Any],
        db_config: Optional[DatabaseConfig] = None,
        max_queries: int = 16,
    ) -> None:
        self.engine = engine
        self.schema_data = schema_data
        self.db_config = db_config
        self.roles = discover_schema_roles(schema_data)
        self.max_queries = max_queries
        self._cache: Dict[str, QueryExecutionResult] = {}
        self.query_log: List[MetricQueryOutcome] = []

    @property
    def queries_executed(self) -> int:
        return len(self._cache)

    def run_metric_sql(self, metric_name: str, sql: str) -> MetricQueryOutcome:
        """Validate with Phase 3 guardrails, cache by SQL, and execute read-only."""
        normalized_key = " ".join(sql.strip().rstrip(";").split())
        if normalized_key in self._cache:
            outcome = MetricQueryOutcome(
                metric_name=metric_name,
                sql=normalized_key,
                result=self._cache[normalized_key],
                cached=True,
            )
            self.query_log.append(outcome)
            return outcome

        if len(self._cache) >= self.max_queries:
            err = f"Investigation query budget reached ({self.max_queries} unique queries)."
            outcome = MetricQueryOutcome(
                metric_name=metric_name,
                sql=normalized_key,
                result=QueryExecutionResult(success=False, error=err),
                validation_error=err,
            )
            self.query_log.append(outcome)
            return outcome

        sql_check = analyze_and_validate_sql(sql)
        if not sql_check.is_valid or sql_check.parsed_ast is None:
            outcome = MetricQueryOutcome(
                metric_name=metric_name,
                sql=normalized_key,
                result=QueryExecutionResult(success=False, error=sql_check.error),
                validation_error=sql_check.error,
            )
            self.query_log.append(outcome)
            return outcome

        schema_check = validate_sql_against_schema(sql_check.parsed_ast, self.schema_data)
        if not schema_check.is_valid:
            err = "; ".join(schema_check.errors)
            outcome = MetricQueryOutcome(
                metric_name=metric_name,
                sql=sql_check.sanitized_sql,
                result=QueryExecutionResult(success=False, error=err),
                validation_error=err,
            )
            self.query_log.append(outcome)
            return outcome

        res = execute_read_only_query(
            engine=self.engine,
            validated_sql=sql_check.sanitized_sql,
            config=self.db_config,
        )
        self._cache[normalized_key] = res
        outcome = MetricQueryOutcome(
            metric_name=metric_name,
            sql=sql_check.sanitized_sql,
            result=res,
            cached=False,
        )
        self.query_log.append(outcome)
        return outcome

    def get_date_coverage(self) -> MetricQueryOutcome:
        r = self.roles
        sql = (
            f"SELECT MIN(o.{r.order_date_col}) AS min_date, "
            f"MAX(o.{r.order_date_col}) AS max_date, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders "
            f"FROM {r.order_table} o;"
        )
        return self.run_metric_sql("date_coverage", sql)

    def get_core_kpis(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "core_kpis",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        where = _date_where_clause(r, start_date, end_date)
        sql = (
            f"SELECT COALESCE(SUM({rev}), 0) AS total_revenue, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders, "
            f"CASE WHEN COUNT(DISTINCT o.{r.order_id_col}) > 0 "
            f"THEN COALESCE(SUM({rev}), 0) / COUNT(DISTINCT o.{r.order_id_col}) "
            f"ELSE NULL END AS average_order_value "
            f"{_base_revenue_from(r)} {where};"
        )
        return self.run_metric_sql(label, sql)

    def get_status_breakdown(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "status_breakdown",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        where = _date_where_clause(r, start_date, end_date)
        sql = (
            f"SELECT o.{r.order_status_col} AS order_status, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue "
            f"{_base_revenue_from(r)} {where} "
            f"GROUP BY o.{r.order_status_col} "
            f"ORDER BY total_revenue DESC;"
        )
        return self.run_metric_sql(label, sql)

    def get_product_sales(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "product_sales",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        edge = _find_fk_edge(r, r.line_item_table, r.product_table)
        oi_fk, p_pk = edge
        where = _date_where_clause(r, start_date, end_date)
        qty_expr = f"SUM(oi.{r.quantity_col})" if r.quantity_col else "COUNT(*)"
        cat_select = f", p.{r.category_col} AS category" if r.category_col else ""
        cat_group = f", p.{r.category_col}" if r.category_col else ""
        sql = (
            f"SELECT p.{r.product_name_col} AS product_name{cat_select}, "
            f"{qty_expr} AS units_sold, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue "
            f"{_base_revenue_from(r)} "
            f"JOIN {r.product_table} p ON oi.{oi_fk} = p.{p_pk} "
            f"{where} "
            f"GROUP BY p.{r.product_id_col}, p.{r.product_name_col}{cat_group} "
            f"ORDER BY total_revenue DESC;"
        )
        return self.run_metric_sql(label, sql)

    def get_category_sales(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "category_sales",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        edge = _find_fk_edge(r, r.line_item_table, r.product_table)
        oi_fk, p_pk = edge
        where = _date_where_clause(r, start_date, end_date)
        qty_expr = f"SUM(oi.{r.quantity_col})" if r.quantity_col else "COUNT(*)"
        sql = (
            f"SELECT p.{r.category_col} AS category, "
            f"{qty_expr} AS units_sold, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue "
            f"{_base_revenue_from(r)} "
            f"JOIN {r.product_table} p ON oi.{oi_fk} = p.{p_pk} "
            f"{where} "
            f"GROUP BY p.{r.category_col} "
            f"ORDER BY total_revenue DESC;"
        )
        return self.run_metric_sql(label, sql)

    def get_regional_sales(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "regional_sales",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        edge = _find_fk_edge(r, r.order_table, r.customer_table)
        o_fk, c_pk = edge
        where = _date_where_clause(r, start_date, end_date)
        sql = (
            f"SELECT c.{r.region_col} AS region, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue "
            f"{_base_revenue_from(r)} "
            f"JOIN {r.customer_table} c ON o.{o_fk} = c.{c_pk} "
            f"{where} "
            f"GROUP BY c.{r.region_col} "
            f"ORDER BY total_revenue DESC;"
        )
        return self.run_metric_sql(label, sql)

    def get_customer_spending(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        label: str = "customer_spending",
    ) -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        edge = _find_fk_edge(r, r.order_table, r.customer_table)
        o_fk, c_pk = edge
        where = _date_where_clause(r, start_date, end_date)
        sql = (
            f"SELECT c.{r.customer_id_col} AS customer_id, "
            f"c.{r.customer_name_col} AS customer_name, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue "
            f"{_base_revenue_from(r)} "
            f"JOIN {r.customer_table} c ON o.{o_fk} = c.{c_pk} "
            f"{where} "
            f"GROUP BY c.{r.customer_id_col}, c.{r.customer_name_col} "
            f"ORDER BY total_revenue DESC;"
        )
        return self.run_metric_sql(label, sql)

    def get_trend(self, granularity: str = "monthly") -> MetricQueryOutcome:
        r = self.roles
        rev = r.revenue_expr()
        if granularity == "weekly":
            period_expr = f"YEARWEEK(o.{r.order_date_col}, 1)"
            label = "weekly_trend"
        else:
            period_expr = f"DATE_FORMAT(o.{r.order_date_col}, '%Y-%m')"
            label = "monthly_trend"

        sql = (
            f"SELECT {period_expr} AS period, "
            f"COUNT(DISTINCT o.{r.order_id_col}) AS total_orders, "
            f"COALESCE(SUM({rev}), 0) AS total_revenue, "
            f"CASE WHEN COUNT(DISTINCT o.{r.order_id_col}) > 0 "
            f"THEN COALESCE(SUM({rev}), 0) / COUNT(DISTINCT o.{r.order_id_col}) "
            f"ELSE NULL END AS average_order_value "
            f"{_base_revenue_from(r)} "
            f"GROUP BY period "
            f"ORDER BY period ASC;"
        )
        return self.run_metric_sql(label, sql)
