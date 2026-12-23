"""Schema-aware Text-to-SQL generator powered by the Groq API.

Responsibilities:
- Load database metadata from output/schema.json
- Build a clear, compact prompt with tables, columns, and relationships
- Call the configured Groq model to generate a single MySQL SELECT query
- Return clean SQL text ONLY (never executes SQL directly)
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)


PLACEHOLDER_VALUES = {
    "your_groq_api_key",
    "your_available_model_name",
}

UNSAFE_PREFIX = "UNSAFE_REQUEST:"
INVALID_PREFIX = "INVALID_QUESTION:"


class SQLGenerationError(Exception):
    """Base error raised when Text-to-SQL generation fails."""


class UnsafeQuestionError(SQLGenerationError):
    """Raised when the user asks for a non-read-only operation."""


class InvalidQuestionError(SQLGenerationError):
    """Raised when the question is unrelated or cannot be answered from schema."""


@dataclass(frozen=True)
class GroqConfig:
    """Stores Groq API settings loaded from environment variables."""

    api_key: str
    model: str

    def __repr__(self) -> str:
        return f"GroqConfig(api_key='***', model={self.model!r})"


def _get_required_env(name: str) -> str:
    """Read a required environment variable and reject missing or placeholder values."""
    value = os.getenv(name, "").strip()
    if not value:
        raise SQLGenerationError(
            f"Missing required environment variable '{name}'. "
            "Check your .env file (use .env.example as a template)."
        )
    if value in PLACEHOLDER_VALUES:
        raise SQLGenerationError(
            f"Environment variable '{name}' still contains a placeholder value. "
            "Update your .env file with your real Groq API settings."
        )
    return value


def load_groq_config() -> GroqConfig:
    """Load Groq API key and model name from environment variables."""
    api_key = _get_required_env("GROQ_API_KEY")
    model = _get_required_env("GROQ_MODEL")
    return GroqConfig(api_key=api_key, model=model)


def load_schema_json(schema_path: Path) -> Dict[str, Any]:
    """Load and validate the Phase 1 schema JSON file."""
    if not schema_path.exists():
        raise SQLGenerationError(
            f"Schema file not found at '{schema_path}'. "
            "Run 'python main.py --refresh-schema' first to generate it."
        )

    try:
        with schema_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise SQLGenerationError(
            f"Schema file '{schema_path}' contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict) or "tables" not in data:
        raise SQLGenerationError(
            f"Schema file '{schema_path}' is missing expected 'tables' metadata."
        )

    return data


def build_schema_context(schema_data: Dict[str, Any]) -> str:
    """Format schema.json into concise text suitable for an LLM prompt."""
    db_name = schema_data.get("database_name", "unknown")
    tables: Dict[str, Any] = schema_data.get("tables", {})
    relationships: List[Dict[str, Any]] = schema_data.get("relationships", [])

    lines: List[str] = [f"Database: {db_name}", "", "Tables and Columns:"]

    for table_name, table_info in tables.items():
        lines.append(f"- {table_name}:")
        for col in table_info.get("columns", []):
            flags = []
            if col.get("is_primary_key"):
                flags.append("PK")
            if col.get("is_foreign_key"):
                flags.append("FK")
            if not col.get("nullable", True):
                flags.append("NOT NULL")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"    - {col['name']} ({col['type']}){flag_str}")

    lines.append("")
    lines.append("Foreign-Key Relationships:")
    if relationships:
        for rel in relationships:
            description = rel.get("description")
            if description:
                lines.append(f"- {description}")
    else:
        lines.append("- None")

    return "\n".join(lines)


def _strip_code_fences(raw_text: str) -> str:
    """Remove Markdown code fences if a model wraps the SQL despite instructions."""
    text = raw_text.strip()
    fence_match = re.match(
        r"^```(?:sql|mysql)?\s*\n?(.*?)\n?```$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _sanitize_error(message: str, api_key: str) -> str:
    """Ensure the Groq API key never leaks into any displayed error message."""
    if api_key:
        return message.replace(api_key, "***")
    return message


class SQLGenerator:
    """Converts natural-language questions into MySQL SELECT queries using Groq."""

    def __init__(self, config: GroqConfig, schema_data: Dict[str, Any]) -> None:
        self.config = config
        self.schema_data = schema_data
        self.schema_context = build_schema_context(schema_data)
        self.client = Groq(api_key=config.api_key, timeout=30.0)

    def _build_system_prompt(
        self,
        relevant_schema: Optional[Dict[str, Any]] = None,
        entity_hints: Optional[List[str]] = None,
    ) -> str:
        """Create strict instructions telling the LLM to output read-only MySQL SQL."""
        active_schema = relevant_schema if relevant_schema else self.schema_data
        schema_context = (
            build_schema_context(active_schema)
            if relevant_schema
            else self.schema_context
        )
        db_name = active_schema.get("database_name", "the database")
        hints_block = ""
        if entity_hints:
            bullet_hints = "\n".join(f"- {hint}" for hint in entity_hints)
            hints_block = f"\n\nConfirmed Database Entity Hints:\n{bullet_hints}"

        return (
            f"You are an expert MySQL SQL generator for the database '{db_name}'.\n"
            "Your job is to convert a user's natural-language question into ONE valid, "
            "read-only MySQL SELECT query.\n\n"
            "Strict rules:\n"
            "1. Output ONLY the raw SQL query. Do NOT use Markdown code fences, backticks "
            "around the whole query, explanations, or comments.\n"
            "2. Only generate read-only SELECT queries (including JOIN, GROUP BY, HAVING, "
            "ORDER BY, LIMIT, subqueries, and CTEs with WITH ... SELECT).\n"
            "3. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, "
            "GRANT, REVOKE, or multiple SQL statements.\n"
            "4. Never invent table names or column names. Use ONLY the tables and columns "
            "listed in the schema below.\n"
            "5. Use the listed foreign-key relationships whenever JOINs are needed.\n"
            "6. If the user asks to modify, delete, insert, update, drop, alter, or grant "
            "permissions, respond ONLY with:\n"
            f"   {UNSAFE_PREFIX} Only read-only SELECT queries are allowed.\n"
            "7. If the question is unrelated to the database or asks for tables/columns "
            "that do not exist in the schema, respond ONLY with:\n"
            f"   {INVALID_PREFIX} <short explanation>\n\n"
            "Database Schema:\n"
            f"{schema_context}"
            f"{hints_block}"
        )

    def generate_sql(
        self,
        question: str,
        relevant_schema: Optional[Dict[str, Any]] = None,
        entity_hints: Optional[List[str]] = None,
    ) -> str:
        """Generate a MySQL SELECT query from a natural-language question.

        Optionally accepts a focused schema subset and normalized entity hints
        from Phase 4 Elasticsearch retrieval. Never executes SQL directly.
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            raise InvalidQuestionError("Please enter a non-empty question.")

        system_prompt = self._build_system_prompt(
            relevant_schema=relevant_schema,
            entity_hints=entity_hints,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": cleaned_question},
                ],
                temperature=0,
            )
        except AuthenticationError as exc:
            raise SQLGenerationError(
                "Invalid Groq API key. Please verify GROQ_API_KEY in your .env file."
            ) from exc
        except RateLimitError as exc:
            raise SQLGenerationError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise SQLGenerationError(
                "Could not reach the Groq API. Check your internet connection and try again."
            ) from exc
        except APIStatusError as exc:
            safe_detail = _sanitize_error(str(exc), self.config.api_key)
            raise SQLGenerationError(
                f"Groq API request failed (status {exc.status_code}). "
                f"Check GROQ_MODEL in .env. Details: {safe_detail}"
            ) from exc
        except Exception as exc:  # pragma: no cover - defensive fallback
            safe_detail = _sanitize_error(str(exc), self.config.api_key)
            raise SQLGenerationError(
                f"Unexpected error calling Groq API: {safe_detail}"
            ) from exc

        choices = getattr(response, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise SQLGenerationError(
                "The Groq API returned an empty response. Please try rephrasing your question."
            )

        raw_output = choices[0].message.content
        cleaned_output = _strip_code_fences(raw_output)

        if not cleaned_output:
            raise SQLGenerationError("The LLM returned an empty SQL response.")

        if cleaned_output.upper().startswith(UNSAFE_PREFIX):
            reason = cleaned_output[len(UNSAFE_PREFIX) :].strip() or (
                "Only read-only SELECT queries are allowed."
            )
            raise UnsafeQuestionError(reason)

        if cleaned_output.upper().startswith(INVALID_PREFIX):
            reason = cleaned_output[len(INVALID_PREFIX) :].strip() or (
                "Question cannot be answered using the current database schema."
            )
            raise InvalidQuestionError(reason)

        return cleaned_output
