"""Tests for Phase 5 Business Intelligence & Root Cause Investigation."""

from decimal import Decimal
from pathlib import Path
import sys

from dotenv import load_dotenv
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai import load_schema_json
from database import (
    analyze_and_validate_sql,
    create_db_engine,
    load_db_config,
    test_connection as check_db_connection,
    validate_sql_against_schema,
)
from intelligence import (
    MetricAnalyzer,
    QuestionIntent,
    build_investigation_plan,
    classify_question,
    detect_assumed_direction,
    discover_schema_roles,
    format_insight_report,
    format_investigation_details,
    run_investigation,
    safe_pct_change,
    verify_investigation,
)


@pytest.fixture(scope="module")
def live_ctx():
    env_file = PROJECT_ROOT / ".env"
    schema_file = PROJECT_ROOT / "output" / "schema.json"
    if not env_file.exists() or not schema_file.exists():
        pytest.skip(".env or output/schema.json missing.")
    load_dotenv(env_file)
    db_cfg = load_db_config()
    engine = create_db_engine(db_cfg)
    ok, info = check_db_connection(engine, db_cfg)
    if not ok:
        engine.dispose()
        pytest.skip(f"MySQL unavailable: {info}")
    schema_data = load_schema_json(schema_file)
    try:
        yield engine, db_cfg, schema_data
    finally:
        engine.dispose()


# --- Unit tests: classification, zero/NULL safety, schema role discovery ---


def test_question_classification_routes_appropriately():
    assert classify_question("Show all customers.").intent == QuestionIntent.BASIC_RETRIEVAL
    assert classify_question("What is the weather in Paris?").intent == QuestionIntent.BASIC_RETRIEVAL
    assert classify_question("Which products generate the most revenue?").intent == QuestionIntent.AGGREGATION_COMPARISON
    assert classify_question("Show monthly sales trend").intent == QuestionIntent.TREND_ANALYSIS
    assert classify_question("Why did sales decrease this month?").intent == QuestionIntent.ROOT_CAUSE_INVESTIGATION
    assert classify_question("Which customers have reduced their purchases?").intent == QuestionIntent.ROOT_CAUSE_INVESTIGATION
    assert classify_question("How is overall business performance?").intent == QuestionIntent.BUSINESS_PERFORMANCE


def test_safe_pct_change_handles_zero_and_null():
    pct, note = safe_pct_change(Decimal("100"), Decimal("0"))
    assert pct is None and "zero denominator" in note.lower()

    pct, note = safe_pct_change(0, 0)
    assert pct == 0.0

    pct, note = safe_pct_change(None, 50)
    assert pct is None and "null" in note.lower()

    pct, note = safe_pct_change(75, 100)
    assert pct == -25.0 and note is None


def test_schema_roles_discovery_and_region_proxy_assumption(live_ctx):
    _, _, schema_data = live_ctx
    roles = discover_schema_roles(schema_data)
    assert roles.order_table == "orders"
    assert roles.line_item_table == "order_items"
    assert roles.product_table == "products"
    assert roles.customer_table == "customers"
    assert roles.region_col == "city"
    assert roles.region_is_city_proxy is True
    assert any("proxy" in a.lower() for a in roles.assumptions)


# --- Live dbrix_demo integration tests ---


def test_total_sales_calculation(live_ctx):
    engine, db_cfg, schema_data = live_ctx
    analyzer = MetricAnalyzer(engine, schema_data, db_cfg)
    out = analyzer.get_core_kpis()
    assert out.result.success
    assert Decimal(str(out.result.rows[0]["total_revenue"])) == Decimal("195500.00")
    assert int(out.result.rows[0]["total_orders"]) == 6


def test_compare_sales_two_periods_and_declining_customer(live_ctx):
    engine, db_cfg, schema_data = live_ctx
    analyzer = MetricAnalyzer(engine, schema_data, db_cfg)
    cls = classify_question("Why did sales decrease this month?")
    evidence = run_investigation(analyzer, "Why did sales decrease this month?", cls)
    verification = verify_investigation(evidence)

    # All Nov 2026 -> monthly history insufficient, falls back transparently to 7-day split
    assert evidence.insufficient_history is True
    assert any("monthly comparison is not possible" in n.lower() for n in evidence.limitations)
    assert verification.is_verified is True

    # Verify exact 7-day window delta (2026-11-02..2026-11-08 = 50,500 vs 2026-11-09..2026-11-15 = 86,000)
    assert evidence.previous_period.start_date == "2026-11-02"
    assert evidence.previous_period.end_date == "2026-11-08"
    assert evidence.current_period.start_date == "2026-11-09"
    assert evidence.current_period.end_date == "2026-11-15"
    assert evidence.revenue_delta == Decimal("35500.00")

    # Premise correction: user asked why sales DECREASED, but revenue INCREASED +70.30%.
    assert detect_assumed_direction("Why did sales decrease this month?") == "decrease"
    assert verification.premise_correction is not None
    assert "Sales did not decrease" in verification.direct_answer
    assert "+70.30%" in verification.direct_answer

    # Delivered vs Gross order value split verified independently
    assert evidence.overall_status_split is not None
    assert evidence.overall_status_split.gross_order_value == Decimal("195500.00")
    assert evidence.overall_status_split.delivered_revenue == Decimal("170000.00")
    assert evidence.overall_status_split.pending_order_value == Decimal("24000.00")
    assert evidence.overall_status_split.cancelled_order_value == Decimal("1500.00")

    # Positive vs negative contributors separated (Rohan positive, Priya negative)
    assert any("Rohan Mehta" in f for f in verification.positive_factors)
    assert all("Rohan Mehta" not in f for f in verification.negative_factors)
    assert any("Priya Patel" in f for f in verification.negative_factors)

    # Independent sum checks recorded as passed
    assert any("Product contribution sum verified" in c for c in verification.checks_passed)
    assert any("Region/city contribution sum verified" in c for c in verification.checks_passed)

    priya_movers = [
        c for c in evidence.contributors
        if c.dimension == "customer" and c.entity == "Priya Patel"
    ]
    assert len(priya_movers) == 1
    assert priya_movers[0].delta == Decimal("-25000.00")

    # Default summary must be concise (NO raw SELECT dump), details view contains SQL
    summary = format_insight_report(evidence, verification)
    assert "Sales did not decrease" in summary
    assert "SELECT " not in summary
    assert "Type 'details'" in summary
    assert "NOT monthly" in summary

    details = format_investigation_details(evidence, verification)
    assert "SELECT " in details
    assert "Positive Contributors" in details
    assert "Negative Contributors" in details


def test_top_selling_and_regional_sales(live_ctx):
    engine, db_cfg, schema_data = live_ctx
    analyzer = MetricAnalyzer(engine, schema_data, db_cfg)

    p_out = analyzer.get_product_sales()
    assert p_out.result.success
    assert p_out.result.rows[0]["product_name"] == "Laptop"
    assert Decimal(str(p_out.result.rows[0]["total_revenue"])) == Decimal("110000.00")

    r_out = analyzer.get_regional_sales()
    assert r_out.result.success
    regions = {row["region"]: Decimal(str(row["total_revenue"])) for row in r_out.result.rows}
    assert regions["Mumbai"] == Decimal("66500.00")
    assert regions["Thane"] == Decimal("80000.00")


def test_insufficient_monthly_trend_reported_honestly(live_ctx):
    engine, db_cfg, schema_data = live_ctx
    analyzer = MetricAnalyzer(engine, schema_data, db_cfg)
    cls = classify_question("Show monthly sales trend")
    evidence = run_investigation(analyzer, "Show monthly sales trend", cls)
    assert len(evidence.trend_rows) == 1
    assert evidence.insufficient_history is True
    assert any("multiple periods" in note.lower() for note in evidence.limitations)


def test_every_generated_query_passes_phase3_validation_and_caching(live_ctx):
    engine, db_cfg, schema_data = live_ctx
    analyzer = MetricAnalyzer(engine, schema_data, db_cfg, max_queries=12)
    cls = classify_question("Why did sales decrease this month?")
    evidence = run_investigation(analyzer, "Why did sales decrease this month?", cls)

    assert len(evidence.queries_used) > 0
    for q in evidence.queries_used:
        sql_res = analyze_and_validate_sql(q.sql)
        assert sql_res.is_valid, f"Validator rejected generated SQL: {q.sql} -> {sql_res.error}"
        schema_res = validate_sql_against_schema(sql_res.parsed_ast, schema_data)
        assert schema_res.is_valid, f"Schema check rejected SQL: {q.sql} -> {schema_res.errors}"

    # Calling the exact same metric query again must hit the cache (no extra DB execution).
    before = analyzer.queries_executed
    cached = analyzer.get_date_coverage()
    assert cached.cached is True
    assert analyzer.queries_executed == before


def test_investigation_planner_respects_query_budget(live_ctx):
    _, _, schema_data = live_ctx
    roles = discover_schema_roles(schema_data)
    cls = classify_question("Why did sales decrease?")
    plan = build_investigation_plan(cls, roles, max_queries=3)
    assert len(plan.steps) == 3
