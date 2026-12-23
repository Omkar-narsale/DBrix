"""Database package for DBrix.

Exposes clean helper functions for:
- Phase 1: MySQL connection and automatic schema discovery
- Phase 2: Read-only SQL validation and safe query execution
- Phase 3: Advanced SQL analysis, schema-aware validation, and result validation
"""

from database.connection import (
    DatabaseConfig,
    create_db_engine,
    load_db_config,
    test_connection,
)
from database.query_executor import QueryExecutionResult, execute_read_only_query
from database.result_validator import ResultValidationReport, validate_query_result
from database.schema import discover_schema, save_schema_json
from database.schema_validator import SchemaValidationResult, validate_sql_against_schema
from database.sql_validator import (
    SQLValidationError,
    SQLValidationResult,
    analyze_and_validate_sql,
    validate_read_only_sql,
)

__all__ = [
    "DatabaseConfig",
    "load_db_config",
    "create_db_engine",
    "test_connection",
    "discover_schema",
    "save_schema_json",
    "SQLValidationError",
    "SQLValidationResult",
    "analyze_and_validate_sql",
    "validate_read_only_sql",
    "SchemaValidationResult",
    "validate_sql_against_schema",
    "QueryExecutionResult",
    "execute_read_only_query",
    "ResultValidationReport",
    "validate_query_result",
]
