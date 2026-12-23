"""DBrix — Autonomous Database Intelligence Agent.

Phase 1: MySQL connection & automatic schema discovery (`--refresh-schema`).
Phase 2: Interactive Natural Language to SQL (Text-to-SQL) powered by Groq.
Phase 3: Advanced SQL validation, schema-aware validation, prompt guardrails,
         independent result validation, and safe structured audit logging.
Phase 4: Elasticsearch fuzzy entity search, confidence-based typo correction,
         and intelligent schema retrieval with safe fallback when ES is offline.
Phase 5: Business intelligence metrics, root cause investigation, independent
         answer verification, and evidence-based terminal reporting.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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
from intelligence import (
    MetricAnalyzer,
    QuestionIntent,
    classify_question,
    format_insight_report,
    format_investigation_details,
    run_investigation,
    verify_investigation,
)
from search import (
    AmbiguousMatch,
    ElasticsearchConfig,
    EntityCorrection,
    EntityMatch,
    check_elasticsearch_health,
    create_elasticsearch_client,
    diagnose_elasticsearch,
    load_elasticsearch_config,
    normalize_question_entities,
    retrieve_relevant_schema,
    sanitize_es_error,
    sync_metadata_and_entities,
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


def _prompt_confirm_entity(suggestion: EntityCorrection) -> bool:
    """Ask the user to confirm a medium-confidence fuzzy entity correction."""
    try:
        answer = input(
            f"[CONFIRM] Did you mean '{suggestion.matched_value}' "
            f"({suggestion.table_name}.{suggestion.column_name}, "
            f"score={suggestion.similarity:.2f}) instead of "
            f"'{suggestion.original_term}'? (y/n): "
        ).strip().lower()
        return answer in {"y", "yes"}
    except (KeyboardInterrupt, EOFError):
        return False


def _prompt_choose_ambiguous(ambiguity: AmbiguousMatch) -> Optional[EntityMatch]:
    """Ask the user to pick among closely ranked entity candidates."""
    print(f"[AMBIGUOUS] Multiple matches found for '{ambiguity.original_term}':")
    for idx, cand in enumerate(ambiguity.candidates, start=1):
        print(
            f"  {idx}. {cand.value} "
            f"({cand.table_name}.{cand.column_name}, score={cand.similarity:.2f})"
        )
    print("  0. Keep original word")

    try:
        raw = input("Choose an option number: ").strip()
        choice = int(raw)
        if 1 <= choice <= len(ambiguity.candidates):
            return ambiguity.candidates[choice - 1]
    except (ValueError, KeyboardInterrupt, EOFError):
        pass
    return None


def _init_elasticsearch(es_config: ElasticsearchConfig):
    """Connect to Elasticsearch if reachable; return (client_or_None, status_msg)."""
    try:
        client = create_elasticsearch_client(es_config)
        ok, message = check_elasticsearch_health(client, es_config)
        if ok:
            return client, message
        return None, message
    except Exception as exc:
        return None, sanitize_es_error(exc, es_config)


def print_paginated(text: str, page_size: int = 30) -> None:
    """Print long terminal output in pages when running interactively."""
    lines = text.splitlines()
    if len(lines) <= page_size or not sys.stdin.isatty():
        print(text)
        return

    for start in range(0, len(lines), page_size):
        chunk = lines[start : start + page_size]
        print("\n".join(chunk))
        if start + page_size < len(lines):
            try:
                choice = input("-- Press Enter for more, or 'q' to return -- ").strip().lower()
                if choice in {"q", "quit", "exit"}:
                    return
            except (KeyboardInterrupt, EOFError):
                return


def print_search_diagnostics(es_client, es_config: ElasticsearchConfig) -> int:
    """Print a clear diagnostic report for Elasticsearch connectivity & index."""
    print("\n--- Elasticsearch Diagnostics ---")
    client = es_client
    owns_client = False
    if client is None:
        client = create_elasticsearch_client(es_config)
        owns_client = True

    try:
        diag = diagnose_elasticsearch(client, es_config)
    finally:
        if owns_client:
            try:
                client.close()
            except Exception:
                pass

    print(f"URL          : {diag['url']}")
    print(f"Index        : {diag['index_name']}")
    print(f"Auth Mode    : {diag['auth_mode']}")
    print(f"Verify Certs : {diag['verify_certs']}")
    print(f"Connected    : {'YES' if diag['connected'] else 'NO'}")
    print(f"Status       : {diag['message']}")

    if diag["connected"]:
        print(f"Index Exists : {'YES' if diag['index_exists'] else 'NO'}")
        if diag["doc_count"] is not None:
            print(f"Documents    : {diag['doc_count']}")
        elif not diag["index_exists"]:
            print("Next step    : Run 'python main.py --sync-search' or type 'sync'.")
        return 0

    print(
        "\nTo start Elasticsearch locally (Windows PowerShell with Docker Desktop running):\n"
        "  docker run -d --name dbrix-es -p 9200:9200 `\n"
        "    -e \"discovery.type=single-node\" -e \"xpack.security.enabled=false\" `\n"
        "    docker.elastic.co/elasticsearch/elasticsearch:8.17.4\n"
        "Then run: python main.py --sync-search"
    )
    return 1


def sync_search_index(es_client, es_config: ElasticsearchConfig, engine, db_config, schema_data: Dict[str, Any]) -> int:
    """Create or refresh the Elasticsearch metadata & approved-entity index."""
    if es_client is None:
        print("[SEARCH WARNING] Elasticsearch is unavailable. Cannot sync index right now.")
        return 1

    print(f"[SEARCH] Syncing Elasticsearch index '{es_config.index_name}'...")
    report = sync_metadata_and_entities(
        client=es_client,
        es_config=es_config,
        engine=engine,
        schema_data=schema_data,
        db_config=db_config,
    )
    if not report.success:
        print(f"[SEARCH ERROR] {report.error}")
        return 1

    print(
        f"[SEARCH] Index '{report.index_name}' synced: "
        f"{report.tables_indexed} tables, {report.columns_indexed} columns, "
        f"{report.entities_indexed} approved entities."
    )
    if report.skipped_columns:
        print(f"[SEARCH] Skipped columns: {', '.join(report.skipped_columns)}")
    return 0


def refresh_schema(
    engine,
    active_db: str,
    password: str,
    es_client=None,
    es_config: Optional[ElasticsearchConfig] = None,
    db_config=None,
) -> int:
    """Run Phase 1 schema discovery and optionally refresh the Elasticsearch index."""
    try:
        schema_data = discover_schema(engine, active_db)
        print_schema_summary(schema_data)
        saved_path = save_schema_json(schema_data, SCHEMA_OUTPUT_PATH)
        print(f"\n[SUCCESS] Schema JSON saved to: {saved_path}")
    except SQLAlchemyError as exc:
        error_text = str(exc).replace(password, "***") if password else str(exc)
        print(f"\n[SCHEMA ERROR] Failed to inspect database schema: {error_text}")
        return 1

    if es_client is not None and es_config is not None:
        sync_search_index(es_client, es_config, engine, db_config, schema_data)
    return 0


def handle_question(
    question: str,
    generator: SQLGenerator,
    engine,
    db_config,
    schema_data: Dict[str, Any],
    es_client=None,
    es_config: Optional[ElasticsearchConfig] = None,
) -> Optional[tuple]:
    """Execute the full DBrix pipeline for one natural-language question.

    Returns (evidence, verification) for Phase 5 analytical reports so the user
    can type `details` afterwards; otherwise returns None.
    """
    extra_secrets = [db_config.password, generator.config.api_key]
    if es_config:
        if es_config.password:
            extra_secrets.append(es_config.password)
        if es_config.api_key:
            extra_secrets.append(es_config.api_key)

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

    # Step 2: Business question classification (Phase 5)
    classification = classify_question(question)
    if classification.intent in {
        QuestionIntent.ROOT_CAUSE_INVESTIGATION,
        QuestionIntent.TREND_ANALYSIS,
        QuestionIntent.BUSINESS_PERFORMANCE,
    }:
        print("\n[ANALYSIS] Running business investigation...")
        analyzer = MetricAnalyzer(engine=engine, schema_data=schema_data, db_config=db_config)
        evidence = run_investigation(
            analyzer=analyzer,
            question=question,
            classification=classification,
            log_cb=print,
        )
        verification = verify_investigation(evidence)
        print(format_insight_report(evidence, verification))

        log_query_event(
            question=question,
            search_status=f"phase5_{classification.intent.value}",
            validation_status="passed" if verification.is_verified else "warning",
            execution_status="success" if verification.is_verified else "partial",
            row_count=sum(q.result.row_count for q in evidence.queries_used if not q.cached),
            result_warnings=verification.warnings,
            extra_secrets=extra_secrets,
        )
        return (evidence, verification)

    # Step 3: Elasticsearch fuzzy matching & intelligent schema retrieval
    effective_question = question
    relevant_schema: Optional[Dict[str, Any]] = None
    entity_hints: List[str] = []
    search_status = "fallback_unavailable"

    if es_client is not None and es_config is not None:
        print("\n[SEARCH] Searching for matching entities...")
        try:
            norm = normalize_question_entities(
                client=es_client,
                config=es_config,
                question=question,
                schema_data=schema_data,
                confirm_callback=_prompt_confirm_entity,
                choose_callback=_prompt_choose_ambiguous,
            )
            effective_question = norm.normalized_question
            entity_hints = norm.entity_hints

            for corr in norm.corrections:
                if corr.applied:
                    print(f"[MATCH] {corr.original_term} -> {corr.matched_value}")

            relevant_schema = retrieve_relevant_schema(
                client=es_client,
                config=es_config,
                question=effective_question,
                schema_data=schema_data,
                matched_tables=norm.matched_tables,
            )
            retrieved_names = ", ".join(relevant_schema.get("tables", {}).keys())
            print(f"[SCHEMA] Retrieved relevant tables: {retrieved_names}")
            search_status = "matched"
        except Exception as exc:
            print(
                f"[SEARCH WARNING] Elasticsearch lookup failed "
                f"({sanitize_es_error(exc, es_config)}). Falling back to full schema."
            )
            effective_question = question
            relevant_schema = None
            entity_hints = []
            search_status = "fallback_error"
    else:
        print("\n[SEARCH] Elasticsearch unavailable — using full schema fallback.")

    # Step 3: Generate SQL (never executes inside generator)
    print("[SQL] Generating query...")
    try:
        candidate_sql = generator.generate_sql(
            effective_question,
            relevant_schema=relevant_schema,
            entity_hints=entity_hints or None,
        )
    except UnsafeQuestionError as exc:
        print(f"\n[BLOCKED] {exc}\n")
        log_query_event(
            question=question,
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            validation_status="blocked_llm",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return
    except InvalidQuestionError as exc:
        print(f"\n[INVALID QUESTION] {exc}\n")
        log_query_event(
            question=question,
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            validation_status="invalid_question",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return
    except SQLGenerationError as exc:
        print(f"\n[GENERATION ERROR] {exc}\n")
        log_query_event(
            question=question,
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            validation_status="generation_error",
            validation_reason=str(exc),
            extra_secrets=extra_secrets,
        )
        return

    print("\nGenerated SQL:")
    print(candidate_sql)

    # Step 4: SQL parsing & advanced read-only safety validation
    sql_check = analyze_and_validate_sql(candidate_sql)
    if not sql_check.is_valid or sql_check.parsed_ast is None:
        print(f"\n[VALIDATION REJECTED] {sql_check.error}\n")
        log_query_event(
            question=question,
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            generated_sql=candidate_sql,
            validation_status="rejected_sql",
            validation_reason=sql_check.error,
            extra_secrets=extra_secrets,
        )
        return

    # Step 5: Full authoritative schema validation (always uses full schema.json!)
    schema_check = validate_sql_against_schema(sql_check.parsed_ast, schema_data)
    if not schema_check.is_valid:
        reason = "; ".join(schema_check.errors)
        print(f"\n[SCHEMA VALIDATION REJECTED] {reason}\n")
        log_query_event(
            question=question,
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            generated_sql=sql_check.sanitized_sql,
            validation_status="rejected_schema",
            validation_reason=reason,
            extra_secrets=extra_secrets,
        )
        return

    print("[VALIDATION] Query passed safety checks.")
    pre_warnings = list(sql_check.warnings) + list(schema_check.warnings)
    for warning in pre_warnings:
        print(f"[WARNING] {warning}")

    # Step 6: Safe read-only execution with timeout & row cap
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
            normalized_question=effective_question if effective_question != question else None,
            search_status=search_status,
            generated_sql=sql_check.sanitized_sql,
            validation_status="passed",
            execution_status="error",
            execution_duration_ms=exec_result.execution_duration_ms,
            row_count=0,
            result_warnings=pre_warnings,
            extra_secrets=extra_secrets,
        )
        return

    # Step 7: Independent result validation
    report = validate_query_result(
        result=exec_result,
        validated_sql=sql_check.sanitized_sql,
        max_rows=DEFAULT_MAX_ROWS,
    )
    all_warnings = pre_warnings + report.warnings

    print("[RESULT] Query executed successfully.")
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
        normalized_question=effective_question if effective_question != question else None,
        search_status=search_status,
        generated_sql=sql_check.sanitized_sql,
        validation_status="passed",
        execution_status="success" if report.is_valid else "result_invalid",
        execution_duration_ms=exec_result.execution_duration_ms,
        row_count=exec_result.row_count,
        result_warnings=all_warnings,
        extra_secrets=extra_secrets,
    )


def run_interactive_cli(
    engine,
    db_config,
    active_db: str,
    es_client=None,
    es_config: Optional[ElasticsearchConfig] = None,
) -> int:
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
    if es_client is not None and es_config is not None:
        print(f"Search   : Elasticsearch ({es_config.index_name})")
    else:
        print("Search   : Unavailable (safe full-schema fallback active)")

    print("\nAsk a question about your database in plain English.")
    print("Commands: 'details', 'sync', 'check-search', 'schema', 'exit'.\n")

    last_investigation = None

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

        if lower_q == "details":
            if last_investigation is None:
                print("\nNo recent business investigation available yet. Ask an analytical question first.\n")
            else:
                ev, ver = last_investigation
                print_paginated(format_investigation_details(ev, ver))
            continue

        if lower_q == "check-search":
            print_search_diagnostics(es_client, es_config)
            print()
            continue

        if lower_q == "schema":
            status = refresh_schema(
                engine,
                active_db,
                db_config.password,
                es_client=es_client,
                es_config=es_config,
                db_config=db_config,
            )
            if status == 0:
                schema_data = load_schema_json(SCHEMA_OUTPUT_PATH)
                generator = SQLGenerator(config=groq_config, schema_data=schema_data)
            print()
            continue

        if lower_q == "sync":
            sync_search_index(es_client, es_config, engine, db_config, schema_data)
            print()
            continue

        inv_result = handle_question(
            question,
            generator,
            engine,
            db_config,
            schema_data,
            es_client=es_client,
            es_config=es_config,
        )
        if inv_result is not None:
            last_investigation = inv_result
        print("Ask another question or type 'exit'.\n")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags."""
    parser = argparse.ArgumentParser(
        description="DBrix - Autonomous Database Intelligence Agent"
    )
    parser.add_argument(
        "--refresh-schema",
        action="store_true",
        help="Run Phase 1 schema discovery, update output/schema.json (and sync ES if available).",
    )
    parser.add_argument(
        "--sync-search",
        action="store_true",
        help="Create/update the Elasticsearch index from schema.json and approved entities, then exit.",
    )
    parser.add_argument(
        "--check-search",
        action="store_true",
        help="Run Elasticsearch connectivity & index diagnostics, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for DBrix Phases 1–4."""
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

    es_config = load_elasticsearch_config()
    es_client, es_status = _init_elasticsearch(es_config)

    if args.check_search:
        try:
            return print_search_diagnostics(es_client, es_config)
        finally:
            if es_client is not None:
                try:
                    es_client.close()
                except Exception:
                    pass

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
        if es_client is not None:
            print(f"\n[SEARCH] {es_status}")
        else:
            print(f"\n[SEARCH WARNING] {es_status} Running in safe fallback mode.")

        if args.refresh_schema:
            print(f"[SUCCESS] Connected to MySQL database '{active_db}'.")
            return refresh_schema(
                engine,
                active_db,
                db_config.password,
                es_client=es_client,
                es_config=es_config,
                db_config=db_config,
            )

        if args.sync_search:
            try:
                schema_data = load_schema_json(SCHEMA_OUTPUT_PATH)
            except SQLGenerationError as exc:
                print(f"\n[SCHEMA ERROR] {exc}")
                return 1
            return sync_search_index(es_client, es_config, engine, db_config, schema_data)

        return run_interactive_cli(
            engine,
            db_config,
            active_db,
            es_client=es_client,
            es_config=es_config,
        )
    finally:
        engine.dispose()
        if es_client is not None:
            try:
                es_client.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
