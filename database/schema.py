"""Automatic, read-only database schema discovery using SQLAlchemy Inspector."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import Engine, inspect


def _format_default(default: Any) -> Any:
    """Convert SQLAlchemy default values to JSON-safe values."""
    if default is None or isinstance(default, (str, int, float, bool)):
        return default
    return str(default)


def discover_schema(engine: Engine, database_name: str) -> Dict[str, Any]:
    """Inspect MySQL metadata and build a clean dictionary describing the schema.

    Only metadata inspection is performed. No table rows are read, modified,
    inserted, updated, or deleted.
    """
    inspector = inspect(engine)
    table_names = sorted(inspector.get_table_names(schema=database_name))

    tables: Dict[str, Dict[str, Any]] = {}
    relationships: List[Dict[str, Any]] = []

    for table_name in table_names:
        raw_columns = inspector.get_columns(table_name, schema=database_name)
        pk_info = inspector.get_pk_constraint(table_name, schema=database_name) or {}
        primary_keys: List[str] = list(pk_info.get("constrained_columns") or [])
        raw_foreign_keys = inspector.get_foreign_keys(table_name, schema=database_name) or []

        fk_column_names = {
            col_name
            for fk in raw_foreign_keys
            for col_name in (fk.get("constrained_columns") or [])
        }

        columns: List[Dict[str, Any]] = []
        for col in raw_columns:
            col_name = col["name"]
            columns.append(
                {
                    "name": col_name,
                    "type": str(col["type"]),
                    "nullable": bool(col.get("nullable", True)),
                    "default": _format_default(col.get("default")),
                    "is_primary_key": col_name in primary_keys,
                    "is_foreign_key": col_name in fk_column_names,
                }
            )

        foreign_keys: List[Dict[str, Any]] = []
        for fk in raw_foreign_keys:
            constrained_cols = list(fk.get("constrained_columns") or [])
            referred_table = fk.get("referred_table")
            referred_cols = list(fk.get("referred_columns") or [])

            fk_entry = {
                "name": fk.get("name"),
                "columns": constrained_cols,
                "referred_table": referred_table,
                "referred_columns": referred_cols,
            }
            foreign_keys.append(fk_entry)

            if referred_table and constrained_cols and referred_cols:
                from_cols_str = ", ".join(constrained_cols)
                to_cols_str = ", ".join(referred_cols)
                relationships.append(
                    {
                        "from_table": table_name,
                        "from_columns": constrained_cols,
                        "to_table": referred_table,
                        "to_columns": referred_cols,
                        "constraint_name": fk.get("name"),
                        "description": (
                            f"{table_name}.({from_cols_str}) -> "
                            f"{referred_table}.({to_cols_str})"
                        ),
                    }
                )

        tables[table_name] = {
            "columns": columns,
            "primary_key": primary_keys,
            "foreign_keys": foreign_keys,
        }

    return {
        "database_name": database_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "table_count": len(table_names),
        "tables": tables,
        "relationships": relationships,
    }


def save_schema_json(schema_data: Dict[str, Any], output_path: Path) -> Path:
    """Write the discovered schema dictionary to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(schema_data, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return output_path
