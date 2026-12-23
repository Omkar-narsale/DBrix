"""Unit tests for independent result validation and mocked query execution."""

from decimal import Decimal
from pathlib import Path
import sys
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.query_executor import QueryExecutionResult, execute_read_only_query
from database.result_validator import validate_query_result


def test_valid_result_passes():
    result = QueryExecutionResult(
        success=True,
        columns=["product_name", "price"],
        rows=[{"product_name": "Laptop", "price": Decimal("55000.00")}],
        row_count=1,
    )
    report = validate_query_result(result, "SELECT product_name, price FROM products;")
    assert report.is_valid
    assert not report.is_empty
    assert report.errors == []
    assert report.warnings == []


def test_empty_result_warns_without_fabricating():
    result = QueryExecutionResult(
        success=True,
        columns=["customer_id", "customer_name"],
        rows=[],
        row_count=0,
    )
    report = validate_query_result(
        result,
        "SELECT customer_id, customer_name FROM customers WHERE city = 'Atlantis';",
    )
    assert report.is_valid
    assert report.is_empty
    assert any("no matching rows" in w.lower() for w in report.warnings)


def test_nan_and_infinity_flagged_as_errors():
    result = QueryExecutionResult(
        success=True,
        columns=["metric_a", "metric_b"],
        rows=[{"metric_a": float("nan"), "metric_b": Decimal("Infinity")}],
        row_count=1,
    )
    report = validate_query_result(result, "SELECT price AS metric_a, price AS metric_b FROM products;")
    assert not report.is_valid
    assert len(report.errors) == 2


def test_null_aggregate_emits_warning():
    result = QueryExecutionResult(
        success=True,
        columns=["total_qty"],
        rows=[{"total_qty": None}],
        row_count=1,
    )
    report = validate_query_result(result, "SELECT SUM(quantity) AS total_qty FROM order_items;")
    assert report.is_valid
    assert any("NULL" in w for w in report.warnings)


def test_truncated_result_emits_warning():
    result = QueryExecutionResult(
        success=True,
        columns=["customer_name"],
        rows=[{"customer_name": f"C{i}"} for i in range(5)],
        row_count=5,
        truncated=True,
    )
    report = validate_query_result(
        result,
        "SELECT customer_name FROM customers;",
        max_rows=5,
    )
    assert report.is_valid
    assert any("capped at 5 rows" in w for w in report.warnings)


def test_column_count_mismatch_fails():
    result = QueryExecutionResult(
        success=True,
        columns=["customer_name"],
        rows=[{"customer_name": "Rahul"}],
        row_count=1,
    )
    report = validate_query_result(result, "SELECT customer_id, customer_name FROM customers;")
    assert not report.is_valid
    assert any("Column count mismatch" in e for e in report.errors)


def test_executor_blocks_unsafe_sql_without_connecting():
    mock_engine = MagicMock()
    res = execute_read_only_query(mock_engine, "DELETE FROM customers WHERE customer_id = 1;")
    assert not res.success
    assert "safety guard" in (res.error or "").lower()
    mock_engine.connect.assert_not_called()


def test_executor_mocked_empty_and_truncation():
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.keys.return_value = ["customer_name"]
    mock_cursor.fetchmany.return_value = [("A",), ("B",), ("C",)]

    # First execute = SET SESSION max_execution_time, second = SELECT
    mock_conn.execute.side_effect = [MagicMock(), mock_cursor, MagicMock()]
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    res = execute_read_only_query(mock_engine, "SELECT customer_name FROM customers;", max_rows=2)
    assert res.success
    assert res.row_count == 2
    assert res.truncated is True
    assert res.rows == [{"customer_name": "A"}, {"customer_name": "B"}]
    assert mock_conn.rollback.called
