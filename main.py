"""DBrix — Autonomous Database Intelligence Agent.

Phase 1: MySQL connection & automatic schema discovery (`--refresh-schema`).
Phase 2: Interactive Natural Language to SQL (Text-to-SQL) powered by Groq.
Phase 3: Advanced SQL validation, schema-aware validation, prompt guardrails,
         independent result validation, and safe structured audit logging.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError

from ai import (
    InvalidQuestionError,
    SQLGenerationError,
    SQLGenerator,
    UnsafeQuestionError,
    check_user_question,
    load_groq_config,
    load_schema_json,
)
from database import (
    analyze_and_validate_sql,
    create_db_engine,
    discover_schema,
    execute_read_only_query,
    load_db_config,
    save_schema_json,
    test_connection,
    validate_query_result,
    validate_sql_against_schema,
)
from utils import log_query_event


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
SCHEMA_OUTPUT_PATH = PROJECT_ROOT / "output" / "schema.json"
DEFAULT_MAX_ROWS = 100
DEFAULT_TIMEOUT_SECONDS = 10


def print_schema_summary(schema_data: Dict[str, Any]) -> None:
    """Print a readable summary of discovered tables, columns, and relationships."""
    db_name = schema_data["database_name"]
    tables = schema_data["tables"]
    relationships = schema_data["relationships"]

    print(f"\nDatabase Name : {db_name}")
    print(f"Total Tables  : {schema_data['table_count']}")

    if not tables:
        print("\nNo tables were found in this database.")
        return

    print("\n--- Tables & Columns ---")
    for table_name, details in tables.items():
        print(f"\nTable: {table_name}")
        for col in details["columns"]:
            flags = []
            if col["is_primary_key"]:
                flags.append("PK")
            if col["is_foreign_key"]:
                flags.append("FK")
            flags.append("NULL" if col["nullable"] else "NOT NULL")
            print(f"  - {col['name']} ({col['type']}) [{', '.join(flags)}]")

        if details["primary_key"]:
            print(f"  Primary Key : {', '.join(details['primary_key'])}")

        for fk in details["foreign_keys"]:
            src = ", ".join(fk["columns"])
            ref = ", ".join(fk["referred_columns"])
            print(f"  Foreign Key : ({src}) -> {fk['referred_table']}({ref})")

    print("\n--- Relationships ---")
    if relationships:
        for rel in relationships:
            print(f"  - {rel['description']}")
    else:
        print("  No foreign-key relationships found.")


def format_results_table(columns: List[str], rows: List[Dict[str, Any]]) -> str:
    """Format query result rows into a clean aligned text table."""
    if not columns:
        return "(No columns returned)"

    str_rows = [
        [("" if row.get(col) is None else str(row.get(col))) for col in columns]
        for row in rows
    ]

    widths = [len(col) for col in columns]
    for str_row in str_rows:
        for idx, value in enumerate(str_row):
            if len(value) > widths[idx]:
                widths[idx] = len(value)

    separator = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header = "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns)) + " |"
    lines = [separator, header, separator]

    for str_row in str_rows:
        lines.append(
            "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(str_row)) + " |"
        )
    lines.append(separator)
    return "\n".join(lines)


def refresh_schema(engine, active_db: str, password: str) -> int:
    """Run Phase 1 schema discovery and save output/schema.json."""
    try:
        schema_data = discover_schema(engine, active_db)
        print_schema_summary(schema_data)
        saved_path = save_schema_json(schema_data, SCHEMA_OUTPUT_PATH)
        print(f"\n[SUCCESS] Schema JSON saved to: {saved_path}")
        return 0
    except SQLAlchemyError as exc:
        error_text = str(exc).replace(password, "***") if password else str(exc)
        print(f"\n[SCHEMA ERROR] Failed to inspect database schema: {error_text}")
        return 1


def handle_question(
    question: str,
    generator: SQLGenerator,
    engine,
    db_config,
    schema_data: Dict[str, Any],
) -> None:
    """Execute the full Phase 3 pipeline for one natural-language question.

    Pipeline:
        User Question
          -> Prompt Guardrail
          -> Groq LLM SQL Generation
          -> SQL Parsing & Advanced SQL Validation (SQLGlot)
          -> Schema Validation (tables, columns, aliases, JOINs, DB allowlist)
          -> Read-Only Query Execution (timeout, row cap, rollback)
          -> Independent Result Validation
          -> Verified Results + Safe Audit Log
    """
    extra_secrets = [db_config.password, generator.config.api_key]

    # Step 1: Early prompt-injection & credential-probing guardrail
    prompt_check = check_user_question(question)
    if not prompt_check.allowed:
        print(f"\n[BLOCKED] {prompt_check.reason}\n")
        log_query_event(
            question=question,
            validation_status="blocked_prompt",
            validation_reason=prompt_check.reason,
            extra_secrets=extra_secrets,
        )
        return

    # Step 2: Generate SQL (never executes inside generator)
    try:
        candidate_sql = generator.generate_sql(question)
    except UnsafeQuestionError as exc:
        print(f"\n[BLOCKED] {exc}\n")
        log_query_event(
            question=question,
            validation_status="blocked_llm",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return
    except InvalidQuestionError as exc:
        print(f"\n[INVALID QUESTION] {exc}\n")
        log_query_event(
            question=question,
            validation_status="invalid_question",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return
    except SQLGenerationError as exc:
        print(f"\n[GENERATION ERROR] {exc}\n")
        log_query_event(
            question=question,
            validation_status="generation_error",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return

    print("\nGenerated SQL:")
    print(candidate_sql)

    # Step 3: SQL parsing & advanced read-only safety validation
    sql_check = analyze_and_validate_sql(candidate_sql)
    if not sql_check.is_valid or sql_check.parsed_ast is None:
        print(f"\n[VALIDATION REJECTED] {sql_check.error}\n")
        log_query_event(
            question=question,
            generated_sql=candidate_sql,
            validation_status="rejected_sql",
            validation_reason=sql_check.error,
            extra_secrets=extra_secrets,
        )
        return

    # Step 4: Schema-aware validation (DB allowlist, tables, columns, aliases, JOINs)
    schema_check = validate_sql_against_schema(sql_check.parsed_ast, schema_data)
    if not schema_check.is_valid:
        reason = "; ".join(schema_check.errors)
        print(f"\n[SCHEMA VALIDATION REJECTED] {reason}\n")
        log_query_event(
            question=question,
            generated_sql=sql_check.sanitized_sql,
            validation_status="rejected_schema",
            validation_reason=reason,
            extra_secrets=extra_secrets,
        )
        return

    pre_warnings = list(sql_check.warnings) + list(schema_check.warnings)
    for warning in pre_warnings:
        print(f"[WARNING] {warning}")

    # Step 5: Safe read-only execution with timeout & row cap
    exec_result = execute_read_only_query(
        engine=engine,
        validated_sql=sql_check.sanitized_sql,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        max_rows=DEFAULT_MAX_ROWS,
        config=db_config,
    )

    if not exec_result.success:
        print(f"\n[QUERY ERROR] {exec_result.error}\n")
        log_query_event(
            question=question,
            generated_sql=sql_check.sanitized_sql,
            validation_status="passed",
            execution_status="error",
            execution_duration_ms=exec_result.execution_duration_ms,
            row_count=0,
            result_warnings=pre_warnings,
            extra_secrets=extra_secrets,
        )
        return

    # Step 6: Independent result validation
    report = validate_query_result(
        result=exec_result,
        validated_sql=sql_check.sanitized_sql,
        max_rows=DEFAULT_MAX_ROWS,
    )
    all_warnings = pre_warnings + report.warnings

    print("\nQuery Results:")
    if not report.is_valid:
        print(f"[RESULT VALIDATION ERROR] {'; '.join(report.errors)}\n")
    elif report.is_empty:
        print("No matching rows found.\n")
    else:
        print(format_results_table(exec_result.columns, exec_result.rows))
        row_label = "row" if exec_result.row_count == 1 else "rows"
        print(
            f"{exec_result.row_count} {row_label} returned "
            f"({exec_result.execution_duration_ms:.1f} ms) — {report.summary}\n"
        )

    for warning in report.warnings:
        print(f"[RESULT WARNING] {warning}")
    if report.warnings:
        print()

    log_query_event(
        question=question,
        generated_sql=sql_check.sanitized_sql,
        validation_status="passed",
        execution_status="success" if report.is_valid else "result_invalid",
        execution_duration_ms=exec_result.execution_duration_ms,
        row_count=exec_result.row_count,
        result_warnings=all_warnings,
        extra_secrets=extra_secrets,
    )


def run_interactive_cli(engine, db_config, active_db: str) -> int:
    """Start the interactive DBrix terminal loop."""
    try:
        schema_data = load_schema_json(SCHEMA_OUTPUT_PATH)
    except SQLGenerationError as exc:
        print(f"\n[SCHEMA ERROR] {exc}")
        return 1

    schema_db = str(schema_data.get("database_name", "")).strip()
    if schema_db and schema_db.lower() != active_db.lower():
        print(
            f"\n[CONFIG ERROR] Connected database '{active_db}' does not match "
            f"schema.json database '{schema_db}'. Run 'python main.py --refresh-schema'."
        )
        return 1

    try:
        groq_config = load_groq_config()
    except SQLGenerationError as exc:
        print(f"\n[CONFIG ERROR] {exc}")
        return 1

    generator = SQLGenerator(config=groq_config, schema_data=schema_data)

    print(f"Database : {active_db}")
    print(f"Model    : {groq_config.model}")
    print("\nAsk a question about your database in plain English.")
    print("Type 'schema' to refresh schema.json, or 'exit' to quit.\n")

    while True:
        try:
            question = input("Enter your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting DBrix. Goodbye!")
            return 0

        if not question:
            continue

        lower_q = question.lower()
        if lower_q in {"exit", "quit", "q"}:
            print("Exiting DBrix. Goodbye!")
            return 0

        if lower_q == "schema":
            status = refresh_schema(engine, active_db, db_config.password)
            if status == 0:
                schema_data = load_schema_json(SCHEMA_OUTPUT_PATH)
                generator = SQLGenerator(config=groq_config, schema_data=schema_data)
            print()
            continue

        handle_question(question, generator, engine, db_config, schema_data)
        print("Ask another question or type 'exit'.\n")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags."""
    parser = argparse.ArgumentParser(
        description="DBrix - Autonomous Database Intelligence Agent"
    )
    parser.add_argument(
        "--refresh-schema",
        action="store_true",
        help="Run Phase 1 schema discovery, update output/schema.json, and exit.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for DBrix Phase 1 (schema refresh) and Phase 3 (Text-to-SQL)."""
    args = parse_args()

    print("=" * 60)
    print("DBrix - Autonomous Database Intelligence Agent")
    print("=" * 60)

    if not ENV_FILE.exists():
        print(
            "\n[ERROR] .env file not found.\n"
            "Copy .env.example to .env and fill in your MySQL and Groq settings."
        )
        return 1

    load_dotenv(dotenv_path=ENV_FILE)

    try:
        db_config = load_db_config()
    except ValueError as exc:
        print(f"\n[CONFIG ERROR] {exc}")
        return 1

    engine = create_db_engine(db_config)
    try:
        connected, info = test_connection(engine, db_config)
        if not connected:
            print(f"\n[CONNECTION FAILED] {info}")
            print(
                "\nTroubleshooting tips:\n"
                "  1. Make sure the MySQL service (MySQL80) is running.\n"
                "  2. Double-check DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, and DB_NAME in .env.\n"
                "  3. Confirm the MySQL user has SELECT/metadata access to the database."
            )
            return 1

        active_db = info
        if args.refresh_schema:
            print(f"\n[SUCCESS] Connected to MySQL database '{active_db}'.")
            return refresh_schema(engine, active_db, db_config.password)

        return run_interactive_cli(engine, db_config, active_db)
    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
