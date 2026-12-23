"""Root cause investigation engine for DBrix Phase 5.

Refinements:
- Detects user premise direction (e.g., "decrease" vs "increase") so DBrix
  explicitly refutes false assumptions.
- Separates Gross Order Value from Delivered Revenue, Pending Order Value, and
  Cancelled Order Value using the actual status values found in the database.
- Separates positive contributors from negative contributors and never presents
  a positive mover as the cause of a decline.
- Clearly distinguishes short fallback windows (7-day / midpoint) from monthly
  comparisons and never invents historical trends.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from intelligence.investigation_planner import build_investigation_plan
from intelligence.metric_analyzer import MetricAnalyzer, MetricQueryOutcome, safe_pct_change
from intelligence.question_classifier import QuestionClassification


@dataclass
class PeriodWindow:
    label: str
    start_date: str
    end_date: str
    days: int


@dataclass
class StatusRevenueSplit:
    """Explicit separation of order-status buckets (never silently combined)."""

    gross_order_value: Decimal = Decimal("0")
    delivered_revenue: Decimal = Decimal("0")
    pending_order_value: Decimal = Decimal("0")
    cancelled_order_value: Decimal = Decimal("0")
    other_status_value: Decimal = Decimal("0")
    gross_orders: int = 0
    delivered_orders: int = 0
    pending_orders: int = 0
    cancelled_orders: int = 0
    status_values: List[str] = field(default_factory=list)


@dataclass
class ContributorImpact:
    dimension: str
    entity: str
    previous_value: Decimal
    current_value: Decimal
    delta: Decimal
    pct_change: Optional[float]
    pct_note: Optional[str] = None


@dataclass
class InvestigationEvidence:
    question: str
    classification: QuestionClassification
    period_mode: str  # "monthly", "weekly", "midpoint_split", "single_period", "none"
    assumed_direction: Optional[str] = None  # "decrease", "increase", or None
    current_period: Optional[PeriodWindow] = None
    previous_period: Optional[PeriodWindow] = None
    date_range_min: Optional[str] = None
    date_range_max: Optional[str] = None
    total_orders_in_db: int = 0

    current_kpis: Dict[str, Any] = field(default_factory=dict)
    previous_kpis: Dict[str, Any] = field(default_factory=dict)
    overall_status_split: Optional[StatusRevenueSplit] = None
    current_status_split: Optional[StatusRevenueSplit] = None
    previous_status_split: Optional[StatusRevenueSplit] = None

    revenue_delta: Optional[Decimal] = None
    revenue_pct_change: Optional[float] = None
    delivered_delta: Optional[Decimal] = None
    delivered_pct_change: Optional[float] = None
    order_count_delta: Optional[int] = None
    orders_pct_change: Optional[float] = None
    aov_pct_change: Optional[float] = None

    status_rows: List[Dict[str, Any]] = field(default_factory=list)
    trend_rows: List[Dict[str, Any]] = field(default_factory=list)
    product_rows: List[Dict[str, Any]] = field(default_factory=list)
    region_rows: List[Dict[str, Any]] = field(default_factory=list)

    contributors: List[ContributorImpact] = field(default_factory=list)
    positive_contributors: List[ContributorImpact] = field(default_factory=list)
    negative_contributors: List[ContributorImpact] = field(default_factory=list)

    assumptions: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    queries_used: List[MetricQueryOutcome] = field(default_factory=list)
    insufficient_history: bool = False


_DECLINE_PREMISE_RE = re.compile(
    r"\b(decreas(?:e|ed|ing)|drop(?:ped|ping)?|declin(?:e|ed|ing)|fell|fall(?:ing)?|down|lower|slump)\b",
    re.IGNORECASE,
)
_INCREASE_PREMISE_RE = re.compile(
    r"\b(increas(?:e|ed|ing)|grew|grow(?:n|ing)?|rose|ris(?:e|ing)|up|higher|surge(?:d)?)\b",
    re.IGNORECASE,
)


def detect_assumed_direction(question: str) -> Optional[str]:
    """Detect whether the user's question assumes a decline or an increase."""
    has_dec = bool(_DECLINE_PREMISE_RE.search(question))
    has_inc = bool(_INCREASE_PREMISE_RE.search(question))
    if has_dec and not has_inc:
        return "decrease"
    if has_inc and not has_dec:
        return "increase"
    return None


def _to_decimal(val: Any) -> Decimal:
    if val is None:
        return Decimal("0")
    return Decimal(str(val))


def build_status_split(rows: List[Dict[str, Any]]) -> StatusRevenueSplit:
    """Group raw status breakdown rows into explicit Gross/Delivered/Pending/Cancelled buckets."""
    split = StatusRevenueSplit()
    statuses: List[str] = []
    for row in rows:
        status_raw = str(row.get("order_status") or "Unknown").strip()
        status_lower = status_raw.lower()
        rev = _to_decimal(row.get("total_revenue"))
        orders = int(row.get("total_orders") or 0)

        statuses.append(status_raw)
        split.gross_order_value += rev
        split.gross_orders += orders

        if status_lower in {"delivered", "completed", "fulfilled", "shipped"}:
            split.delivered_revenue += rev
            split.delivered_orders += orders
        elif status_lower in {"pending", "processing", "open", "placed"}:
            split.pending_order_value += rev
            split.pending_orders += orders
        elif status_lower in {"cancelled", "canceled", "refunded", "returned"}:
            split.cancelled_order_value += rev
            split.cancelled_orders += orders
        else:
            split.other_status_value += rev

    split.status_values = statuses
    return split


def _choose_comparison_periods(
    min_d: date,
    max_d: date,
    preferred_granularity: str,
) -> Tuple[str, Optional[PeriodWindow], Optional[PeriodWindow], List[str]]:
    """Choose fair, non-overlapping comparison windows from real DB date coverage."""
    span_days = (max_d - min_d).days + 1
    notes: List[str] = []

    if span_days < 2:
        notes.append(
            f"All orders fall on a single date ({min_d.isoformat()}); "
            "period-over-period comparison is not possible."
        )
        single = PeriodWindow("available_data", min_d.isoformat(), max_d.isoformat(), span_days)
        return "single_period", single, None, notes

    has_two_months = (min_d.year, min_d.month) != (max_d.year, max_d.month)
    if preferred_granularity == "monthly" and not has_two_months:
        notes.append(
            f"Only {min_d.strftime('%Y-%m')} data exists ({min_d.isoformat()} to "
            f"{max_d.isoformat()}); monthly comparison is NOT possible."
        )

    if has_two_months and preferred_granularity in {"monthly", "auto"}:
        cur_start = date(max_d.year, max_d.month, 1)
        prev_end = cur_start - timedelta(days=1)
        prev_start = date(prev_end.year, prev_end.month, 1)
        cur_win = PeriodWindow(
            "current_month",
            cur_start.isoformat(),
            max_d.isoformat(),
            (max_d - cur_start).days + 1,
        )
        prev_win = PeriodWindow(
            "previous_month",
            prev_start.isoformat(),
            prev_end.isoformat(),
            (prev_end - prev_start).days + 1,
        )
        if cur_win.days != prev_win.days:
            notes.append(
                f"Comparison periods have unequal lengths ({prev_win.days}d vs {cur_win.days}d)."
            )
        return "monthly", cur_win, prev_win, notes

    if span_days >= 14:
        cur_start = max_d - timedelta(days=6)
        prev_end = cur_start - timedelta(days=1)
        prev_start = max(min_d, prev_end - timedelta(days=6))
        cur_win = PeriodWindow("latest_7_days", cur_start.isoformat(), max_d.isoformat(), (max_d - cur_start).days + 1)
        prev_win = PeriodWindow("prior_7_days", prev_start.isoformat(), prev_end.isoformat(), (prev_end - prev_start).days + 1)
        if preferred_granularity == "monthly" and not has_two_months:
            notes.append(
                f"Using equal 7-day comparison ({prev_win.start_date}..{prev_win.end_date} "
                f"vs {cur_win.start_date}..{cur_win.end_date}) — this is NOT a monthly comparison."
            )
        if cur_win.days != prev_win.days:
            notes.append(
                f"Comparison windows have unequal lengths ({prev_win.days}d vs {cur_win.days}d)."
            )
        return "weekly", cur_win, prev_win, notes

    half = span_days // 2
    prev_end = min_d + timedelta(days=half - 1)
    cur_start = prev_end + timedelta(days=1)
    prev_win = PeriodWindow("earlier_half", min_d.isoformat(), prev_end.isoformat(), (prev_end - min_d).days + 1)
    cur_win = PeriodWindow("later_half", cur_start.isoformat(), max_d.isoformat(), (max_d - cur_start).days + 1)
    notes.append(
        f"Limited {span_days}-day span; using midpoint split "
        f"({prev_win.start_date}..{prev_win.end_date} vs {cur_win.start_date}..{cur_win.end_date}) "
        "— NOT a monthly comparison."
    )
    return "midpoint_split", cur_win, prev_win, notes


def _compare_dimension_rows(
    dimension_name: str,
    key_col: str,
    prev_rows: List[Dict[str, Any]],
    cur_rows: List[Dict[str, Any]],
) -> List[ContributorImpact]:
    """Compute exact per-entity revenue deltas between previous and current period."""
    prev_map = {str(row.get(key_col)): _to_decimal(row.get("total_revenue")) for row in prev_rows}
    cur_map = {str(row.get(key_col)): _to_decimal(row.get("total_revenue")) for row in cur_rows}
    entities = sorted(set(prev_map.keys()) | set(cur_map.keys()))

    impacts: List[ContributorImpact] = []
    for entity in entities:
        p_val = prev_map.get(entity, Decimal("0"))
        c_val = cur_map.get(entity, Decimal("0"))
        delta = c_val - p_val
        pct, note = safe_pct_change(c_val, p_val)
        impacts.append(
            ContributorImpact(
                dimension=dimension_name,
                entity=entity,
                previous_value=p_val,
                current_value=c_val,
                delta=delta,
                pct_change=pct,
                pct_note=note,
            )
        )
    return impacts


def run_investigation(
    analyzer: MetricAnalyzer,
    question: str,
    classification: QuestionClassification,
    log_cb: Optional[Callable[[str], None]] = None,
) -> InvestigationEvidence:
    """Execute a bounded, evidence-based investigation using validated SQL queries."""
    emit = log_cb or (lambda _msg: None)
    roles = analyzer.roles
    plan = build_investigation_plan(classification, roles, max_queries=analyzer.max_queries)

    evidence = InvestigationEvidence(
        question=question,
        classification=classification,
        period_mode="none",
        assumed_direction=detect_assumed_direction(question),
        assumptions=list(roles.assumptions),
        limitations=list(plan.skipped_dimensions),
    )

    if not roles.has_revenue_support() or not roles.order_table:
        evidence.insufficient_history = True
        evidence.limitations.append(
            "Database schema does not contain identifiable order/revenue columns."
        )
        return evidence

    # Step 1: Date coverage
    min_d: Optional[date] = None
    max_d: Optional[date] = None
    if roles.order_date_col:
        cov = analyzer.get_date_coverage()
        if cov.result.success and cov.result.rows:
            row = cov.result.rows[0]
            min_raw = row.get("min_date")
            max_raw = row.get("max_date")
            evidence.total_orders_in_db = int(row.get("total_orders") or 0)
            if isinstance(min_raw, date) and isinstance(max_raw, date):
                min_d, max_d = min_raw, max_raw
            elif min_raw and max_raw:
                min_d = date.fromisoformat(str(min_raw)[:10])
                max_d = date.fromisoformat(str(max_raw)[:10])
            if min_d and max_d:
                evidence.date_range_min = min_d.isoformat()
                evidence.date_range_max = max_d.isoformat()

    if evidence.total_orders_in_db and evidence.total_orders_in_db < 20:
        evidence.limitations.append(
            f"Small sample size: only {evidence.total_orders_in_db} orders exist in the database."
        )

    # Trend-only branch
    if classification.intent.value == "trend_analysis":
        gran = classification.granularity if classification.granularity != "auto" else "monthly"
        emit(f"[SQL] Checking {gran} trend...")
        trend_out = analyzer.get_trend(granularity=gran)
        if trend_out.result.success:
            evidence.trend_rows = trend_out.result.rows
            if len(evidence.trend_rows) < 2:
                evidence.insufficient_history = True
                evidence.limitations.append(
                    f"Only {len(evidence.trend_rows)} {gran} period exists; "
                    "multiple periods are required to establish a trend."
                )
        evidence.queries_used = list(analyzer.query_log)
        return evidence

    # Business performance snapshot branch
    if classification.intent.value == "business_performance":
        emit("[METRIC] Computing business KPIs...")
        kpi_out = analyzer.get_core_kpis(label="overall_kpis")
        if kpi_out.result.success and kpi_out.result.rows:
            evidence.current_kpis = kpi_out.result.rows[0]
        if roles.order_status_col:
            st_out = analyzer.get_status_breakdown(label="overall_status_breakdown")
            if st_out.result.success:
                evidence.status_rows = st_out.result.rows
                evidence.overall_status_split = build_status_split(st_out.result.rows)
        if roles.product_table and roles.product_name_col:
            p_out = analyzer.get_product_sales()
            if p_out.result.success:
                evidence.product_rows = p_out.result.rows
        if roles.customer_table and roles.region_col:
            r_out = analyzer.get_regional_sales()
            if r_out.result.success:
                evidence.region_rows = r_out.result.rows
        evidence.queries_used = list(analyzer.query_log)
        return evidence

    # Root Cause Investigation branch
    if min_d is None or max_d is None:
        evidence.insufficient_history = True
        evidence.limitations.append("No valid order dates found; cannot run period comparison.")
        evidence.queries_used = list(analyzer.query_log)
        return evidence

    mode, cur_win, prev_win, period_notes = _choose_comparison_periods(
        min_d, max_d, classification.granularity
    )
    evidence.period_mode = mode
    evidence.current_period = cur_win
    evidence.previous_period = prev_win
    evidence.limitations.extend(period_notes)
    if mode in {"single_period", "weekly", "midpoint_split"} and classification.granularity == "monthly":
        evidence.insufficient_history = True

    if cur_win and prev_win:
        emit(
            f"[METRIC] Comparing {prev_win.start_date}..{prev_win.end_date} "
            f"vs {cur_win.start_date}..{cur_win.end_date}..."
        )
        cur_kpi = analyzer.get_core_kpis(cur_win.start_date, cur_win.end_date, label="current_period_kpis")
        prev_kpi = analyzer.get_core_kpis(prev_win.start_date, prev_win.end_date, label="previous_period_kpis")

        if cur_kpi.result.success and cur_kpi.result.rows:
            evidence.current_kpis = cur_kpi.result.rows[0]
        if prev_kpi.result.success and prev_kpi.result.rows:
            evidence.previous_kpis = prev_kpi.result.rows[0]

        if evidence.current_kpis and evidence.previous_kpis:
            cur_rev = _to_decimal(evidence.current_kpis.get("total_revenue"))
            prev_rev = _to_decimal(evidence.previous_kpis.get("total_revenue"))
            evidence.revenue_delta = cur_rev - prev_rev
            evidence.revenue_pct_change, note = safe_pct_change(cur_rev, prev_rev)
            if note:
                evidence.limitations.append(note)

            cur_orders = int(evidence.current_kpis.get("total_orders") or 0)
            prev_orders = int(evidence.previous_kpis.get("total_orders") or 0)
            evidence.order_count_delta = cur_orders - prev_orders
            evidence.orders_pct_change, _ = safe_pct_change(cur_orders, prev_orders)
            evidence.aov_pct_change, _ = safe_pct_change(
                evidence.current_kpis.get("average_order_value"),
                evidence.previous_kpis.get("average_order_value"),
            )

        if roles.order_status_col:
            st_overall = analyzer.get_status_breakdown(label="overall_status_breakdown")
            if st_overall.result.success:
                evidence.status_rows = st_overall.result.rows
                evidence.overall_status_split = build_status_split(st_overall.result.rows)

            st_prev = analyzer.get_status_breakdown(prev_win.start_date, prev_win.end_date, label="status_prev")
            st_cur = analyzer.get_status_breakdown(cur_win.start_date, cur_win.end_date, label="status_cur")
            if st_prev.result.success and st_cur.result.success:
                evidence.previous_status_split = build_status_split(st_prev.result.rows)
                evidence.current_status_split = build_status_split(st_cur.result.rows)
                evidence.delivered_delta = (
                    evidence.current_status_split.delivered_revenue
                    - evidence.previous_status_split.delivered_revenue
                )
                evidence.delivered_pct_change, _ = safe_pct_change(
                    evidence.current_status_split.delivered_revenue,
                    evidence.previous_status_split.delivered_revenue,
                )

        # Dimension comparisons (product, region/city, customer)
        all_impacts: List[ContributorImpact] = []
        if roles.product_table and roles.product_name_col:
            p_prev = analyzer.get_product_sales(prev_win.start_date, prev_win.end_date, "product_prev")
            p_cur = analyzer.get_product_sales(cur_win.start_date, cur_win.end_date, "product_cur")
            if p_prev.result.success and p_cur.result.success:
                all_impacts.extend(
                    _compare_dimension_rows("product", "product_name", p_prev.result.rows, p_cur.result.rows)
                )

        if roles.customer_table and roles.region_col:
            r_prev = analyzer.get_regional_sales(prev_win.start_date, prev_win.end_date, "region_prev")
            r_cur = analyzer.get_regional_sales(cur_win.start_date, cur_win.end_date, "region_cur")
            if r_prev.result.success and r_cur.result.success:
                all_impacts.extend(
                    _compare_dimension_rows("region/city", "region", r_prev.result.rows, r_cur.result.rows)
                )

        if roles.customer_table and roles.customer_name_col:
            c_prev = analyzer.get_customer_spending(prev_win.start_date, prev_win.end_date, "customer_prev")
            c_cur = analyzer.get_customer_spending(cur_win.start_date, cur_win.end_date, "customer_cur")
            if c_prev.result.success and c_cur.result.success:
                all_impacts.extend(
                    _compare_dimension_rows("customer", "customer_name", c_prev.result.rows, c_cur.result.rows)
                )

        evidence.contributors = sorted(all_impacts, key=lambda item: abs(item.delta), reverse=True)
        evidence.positive_contributors = sorted(
            [c for c in all_impacts if c.delta > 0],
            key=lambda item: item.delta,
            reverse=True,
        )
        evidence.negative_contributors = sorted(
            [c for c in all_impacts if c.delta < 0],
            key=lambda item: item.delta,
        )
    elif cur_win:
        cur_kpi = analyzer.get_core_kpis(cur_win.start_date, cur_win.end_date, label="single_period_kpis")
        if cur_kpi.result.success and cur_kpi.result.rows:
            evidence.current_kpis = cur_kpi.result.rows[0]

    evidence.queries_used = list(analyzer.query_log)
    return evidence
