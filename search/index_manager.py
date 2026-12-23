"""Elasticsearch index lifecycle and safe metadata/entity synchronization.

Security rules:
- Indexes ONLY schema metadata (tables, columns) and approved low-cardinality
  categorical entity values (e.g. product_name, category, city, order_status).
- NEVER indexes PII/sensitive columns (email, customer_name, password, phone,
  address, etc.) or raw transaction rows.
- Uses deterministic document IDs so repeated syncs update in place without
  creating duplicate documents.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Any, Dict, List, Optional, Set

from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import ApiError
from sqlalchemy import Engine

from database.connection import DatabaseConfig
from database.query_executor import execute_read_only_query
from database.schema_validator import validate_sql_against_schema
from database.sql_validator import analyze_and_validate_sql
from search.elasticsearch_client import ElasticsearchConfig, sanitize_es_error


# Columns that are explicitly approved for entity indexing if present in schema.json.
DEFAULT_APPROVED_ENTITY_COLUMNS = {
    "product_name",
    "category",
    "brand",
    "city",
    "state",
    "country",
    "region",
    "order_status",
    "status",
    "payment_method",
    "department",
}

# Columns that must NEVER be indexed, even if someone tries to allowlist them.
BLOCKED_PII_KEYWORDS = {
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "api_key",
    "email",
    "phone",
    "mobile_number",
    "contact",
    "address",
    "street",
    "zip",
    "postal",
    "ssn",
    "passport",
    "aadhaar",
    "pan",
    "card",
    "cvv",
    "account_number",
    "customer_name",
    "first_name",
    "last_name",
    "full_name",
    "username",
    "user_name",
    "dob",
    "birth",
}

MAX_DISTINCT_ENTITY_VALUES = 200

INDEX_MAPPINGS: Dict[str, Any] = {
    "settings": {
        "analysis": {
            "analyzer": {
                "dbrix_text": {
                    "type": "standard",
                    "stopwords": "_none_",
                }
            }
        }
    },
    "mappings": {
        "properties": {
            "doc_type": {"type": "keyword"},
            "database_name": {"type": "keyword"},
            "table_name": {"type": "keyword"},
            "column_name": {"type": "keyword"},
            "value": {"type": "keyword"},
            "value_lower": {"type": "keyword"},
            "value_text": {"type": "text", "analyzer": "dbrix_text"},
            "description": {"type": "text", "analyzer": "dbrix_text"},
            "data_type": {"type": "keyword"},
            "is_primary_key": {"type": "boolean"},
            "is_foreign_key": {"type": "boolean"},
        }
    },
}


@dataclass
class IndexSyncReport:
    """Summary returned after syncing schema and entities to Elasticsearch."""

    success: bool
    index_name: str
    tables_indexed: int = 0
    columns_indexed: int = 0
    entities_indexed: int = 0
    skipped_columns: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _make_doc_id(doc_type: str, table_name: str, column_name: str, value: str) -> str:
    """Build a deterministic ID so re-indexing never creates duplicate docs."""
    raw = f"{doc_type}|{table_name.lower()}|{column_name.lower()}|{value.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _is_pii_column(column_name: str) -> bool:
    """Return True if a column name looks like personal or sensitive data."""
    lower = column_name.lower()
    return any(keyword in lower for keyword in BLOCKED_PII_KEYWORDS)


def _is_text_type(data_type: str) -> bool:
    """Return True if the SQL column type holds strings/categorical text."""
    upper = data_type.upper()
    return any(token in upper for token in ("CHAR", "TEXT", "ENUM"))


def ensure_index_exists(
    client: Elasticsearch,
    config: ElasticsearchConfig,
) -> bool:
    """Create the Elasticsearch index with DBrix mappings if it doesn't exist."""
    if client.indices.exists(index=config.index_name):
        return False
    client.indices.create(index=config.index_name, body=INDEX_MAPPINGS)
    return True


def build_schema_documents(schema_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert output/schema.json tables and columns into Elasticsearch docs."""
    db_name = str(schema_data.get("database_name", "")).strip()
    docs: List[Dict[str, Any]] = []

    for table_name, table_info in schema_data.get("tables", {}).items():
        cols = table_info.get("columns", [])
        col_names = [col["name"] for col in cols]
        readable_table = table_name.replace("_", " ")

        docs.append(
            {
                "_id": _make_doc_id("table", table_name, "", table_name),
                "_source": {
                    "doc_type": "table",
                    "database_name": db_name,
                    "table_name": table_name,
                    "column_name": "",
                    "value": table_name,
                    "value_lower": table_name.lower(),
                    "value_text": f"{table_name} {readable_table}",
                    "description": f"Table {table_name} with columns {', '.join(col_names)}",
                    "data_type": "",
                    "is_primary_key": False,
                    "is_foreign_key": False,
                },
            }
        )

        for col in cols:
            col_name = col["name"]
            readable_col = col_name.replace("_", " ")
            docs.append(
                {
                    "_id": _make_doc_id("column", table_name, col_name, col_name),
                    "_source": {
                        "doc_type": "column",
                        "database_name": db_name,
                        "table_name": table_name,
                        "column_name": col_name,
                        "value": col_name,
                        "value_lower": col_name.lower(),
                        "value_text": f"{col_name} {readable_col}",
                        "description": (
                            f"Column {col_name} ({col['type']}) in table {table_name}"
                        ),
                        "data_type": str(col["type"]),
                        "is_primary_key": bool(col.get("is_primary_key", False)),
                        "is_foreign_key": bool(col.get("is_foreign_key", False)),
                    },
                }
            )

    return docs


def extract_approved_entity_documents(
    engine: Engine,
    schema_data: Dict[str, Any],
    db_config: Optional[DatabaseConfig] = None,
    approved_columns: Optional[Set[str]] = None,
    max_distinct: int = MAX_DISTINCT_ENTITY_VALUES,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Query ONLY approved low-cardinality categorical values from MySQL.

    Every SELECT passes through Phase 3 SQL + schema validation before execution.
    """
    db_name = str(schema_data.get("database_name", "")).strip()
    allowed_cols = {
        c.lower() for c in (approved_columns or DEFAULT_APPROVED_ENTITY_COLUMNS)
    }

    docs: List[Dict[str, Any]] = []
    skipped_columns: List[str] = []

    for table_name, table_info in schema_data.get("tables", {}).items():
        for col in table_info.get("columns", []):
            col_name = col["name"]
            col_lower = col_name.lower()
            qualified = f"{table_name}.{col_name}"

            if _is_pii_column(col_lower):
                skipped_columns.append(f"{qualified} (PII blocked)")
                continue

            if col_lower not in allowed_cols or not _is_text_type(str(col.get("type", ""))):
                continue

            sql = (
                f"SELECT DISTINCT `{col_name}` AS entity_val "
                f"FROM `{table_name}` "
                f"WHERE `{col_name}` IS NOT NULL "
                f"ORDER BY `{col_name}`;"
            )

            sql_check = analyze_and_validate_sql(sql)
            if not sql_check.is_valid or sql_check.parsed_ast is None:
                skipped_columns.append(f"{qualified} (validation failed)")
                continue

            schema_check = validate_sql_against_schema(sql_check.parsed_ast, schema_data)
            if not schema_check.is_valid:
                skipped_columns.append(f"{qualified} (schema check failed)")
                continue

            result = execute_read_only_query(
                engine=engine,
                validated_sql=sql_check.sanitized_sql,
                max_rows=max_distinct,
                config=db_config,
            )
            if not result.success:
                skipped_columns.append(f"{qualified} (query error)")
                continue

            if result.truncated:
                skipped_columns.append(f"{qualified} (exceeds {max_distinct} distinct values)")
                continue

            for row in result.rows:
                raw_val = row.get("entity_val")
                if raw_val is None:
                    continue
                val_str = str(raw_val).strip()
                if not val_str:
                    continue

                docs.append(
                    {
                        "_id": _make_doc_id("entity", table_name, col_name, val_str),
                        "_source": {
                            "doc_type": "entity",
                            "database_name": db_name,
                            "table_name": table_name,
                            "column_name": col_name,
                            "value": val_str,
                            "value_lower": val_str.lower(),
                            "value_text": val_str,
                            "description": (
                                f"{val_str} in {table_name}.{col_name}"
                            ),
                            "data_type": str(col.get("type", "")),
                            "is_primary_key": False,
                            "is_foreign_key": False,
                        },
                    }
                )

    return docs, skipped_columns


def sync_metadata_and_entities(
    client: Elasticsearch,
    es_config: ElasticsearchConfig,
    engine: Engine,
    schema_data: Dict[str, Any],
    db_config: Optional[DatabaseConfig] = None,
    recreate_index: bool = False,
) -> IndexSyncReport:
    """Create/refresh the Elasticsearch index and upsert schema + approved entities."""
    try:
        if recreate_index and client.indices.exists(index=es_config.index_name):
            client.indices.delete(index=es_config.index_name)

        ensure_index_exists(client, es_config)

        schema_docs = build_schema_documents(schema_data)
        entity_docs, skipped = extract_approved_entity_documents(
            engine=engine,
            schema_data=schema_data,
            db_config=db_config,
        )
        all_docs = schema_docs + entity_docs

        actions = [
            {
                "_op_type": "index",
                "_index": es_config.index_name,
                "_id": doc["_id"],
                "_source": doc["_source"],
            }
            for doc in all_docs
        ]

        if actions:
            helpers.bulk(client, actions, refresh="wait_for")

        tables_count = sum(1 for d in schema_docs if d["_source"]["doc_type"] == "table")
        cols_count = sum(1 for d in schema_docs if d["_source"]["doc_type"] == "column")

        return IndexSyncReport(
            success=True,
            index_name=es_config.index_name,
            tables_indexed=tables_count,
            columns_indexed=cols_count,
            entities_indexed=len(entity_docs),
            skipped_columns=skipped,
        )
    except ApiError as exc:
        return IndexSyncReport(
            success=False,
            index_name=es_config.index_name,
            error=f"Elasticsearch indexing error: {sanitize_es_error(exc, es_config)}",
        )
    except Exception as exc:
        return IndexSyncReport(
            success=False,
            index_name=es_config.index_name,
            error=f"Failed to sync Elasticsearch index: {sanitize_es_error(exc, es_config)}",
        )
