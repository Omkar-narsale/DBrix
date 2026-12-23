"""Read-only integration tests against the local `dbrix_demo` MySQL database.

Never modifies, inserts, updates, or deletes any records.
"""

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
    execute_read_only_query,
    load_db_config,
    test_connection as check_db_connection,
    validate_query_result,
    validate_sql_against_schema,
)


@pytest.fixture(scope="module")
def db_context():
    env_file = PROJECT_ROOT / ".env"
    schema_file = PROJECT_ROOT / "output" / "schema.json"
    if not env_file.exists() or not schema_file.exists():
        pytest.skip(".env or output/schema.json not available for integration test.")

    load_dotenv(env_file)
    try:
        db_config = load_db_config()
    except ValueError as exc:
        pytest.skip(f"DB config unavailable: {exc}")

    engine = create_db_engine(db_config)
    ok, info = check_db_connection(engine, db_config)
    if not ok:
        engine.dispose()
        pytest.skip(f"MySQL not reachable: {info}")

    schema_data = load_schema_json(schema_file)
    try:
        yield engine, db_config, schema_data
    finally:
        engine.dispose()


def _run_pipeline(db_context, sql: str):
    engine, db_config, schema_data = db_context
    sql_res = analyze_and_validate_sql(sql)
    assert sql_res.is_valid, f"SQL check failed: {sql_res.error}"
    schema_res = validate_sql_against_schema(sql_res.parsed_ast, schema_data)
    assert schema_res.is_valid, f"Schema check failed: {schema_res.errors}"
    exec_res = execute_read_only_query(engine, sql_res.sanitized_sql, config=db_config)
    assert exec_res.success, f"Execution failed: {exec_res.error}"
    report = validate_query_result(exec_res, sql_res.sanitized_sql)
    assert report.is_valid, f"Result validation failed: {report.errors}"
    return exec_res, report


def test_integration_select_join_groupby_aggregation(db_context):
    sql = """
        SELECT c.customer_id, c.customer_name,
               SUM(oi.quantity * oi.unit_price) AS total_spending
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        GROUP BY c.customer_id, c.customer_name
        ORDER BY total_spending DESC;
    """
    exec_res, report = _run_pipeline(db_context, sql)
    assert exec_res.row_count == 5
    assert not report.is_empty
    assert exec_res.execution_duration_ms >= 0


def test_integration_subquery(db_context):
    sql = """
        SELECT product_name, price
        FROM products
        WHERE price > (SELECT AVG(price) FROM products);
    """
    exec_res, _ = _run_pipeline(db_context, sql)
    assert exec_res.row_count >= 1


def test_integration_cte(db_context):
    sql = """
        WITH top_items AS (
            SELECT product_id, SUM(quantity) AS qty
            FROM order_items
            GROUP BY product_id
        )
        SELECT p.product_name, t.qty
        FROM top_items t
        JOIN products p ON t.product_id = p.product_id
        ORDER BY t.qty DESC
        LIMIT 3;
    """
    exec_res, _ = _run_pipeline(db_context, sql)
    assert exec_res.row_count == 3


def test_integration_empty_result(db_context):
    exec_res, report = _run_pipeline(
        db_context,
        "SELECT customer_id, customer_name FROM customers WHERE city = 'NoSuchCityXYZ';",
    )
    assert exec_res.row_count == 0
    assert report.is_empty
    assert any("no matching rows" in w.lower() for w in report.warnings)


def test_integration_unknown_column_blocked_before_mysql(db_context):
    _, _, schema_data = db_context
    sql_res = analyze_and_validate_sql("SELECT fake_column FROM customers;")
    assert sql_res.is_valid
    schema_res = validate_sql_against_schema(sql_res.parsed_ast, schema_data)
    assert not schema_res.is_valid


def test_integration_unsafe_delete_blocked(db_context):
    engine, db_config, _ = db_context
    before = execute_read_only_query(engine, "SELECT COUNT(*) AS cnt FROM customers;", config=db_config)
    blocked = execute_read_only_query(engine, "DELETE FROM customers;", config=db_config)
    after = execute_read_only_query(engine, "SELECT COUNT(*) AS cnt FROM customers;", config=db_config)
    assert not blocked.success
    assert before.rows[0]["cnt"] == after.rows[0]["cnt"]
