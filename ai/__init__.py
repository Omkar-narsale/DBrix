"""AI package for DBrix.

Provides:
- Phase 2: Schema-aware Text-to-SQL generation using the Groq API
- Phase 3: Prompt-injection and credential-probing guardrails
"""

from ai.prompt_guard import PromptCheckResult, check_user_question
from ai.sql_generator import (
    GroqConfig,
    InvalidQuestionError,
    SQLGenerationError,
    SQLGenerator,
    UnsafeQuestionError,
    load_groq_config,
    load_schema_json,
)

__all__ = [
    "PromptCheckResult",
    "check_user_question",
    "GroqConfig",
    "SQLGenerator",
    "SQLGenerationError",
    "UnsafeQuestionError",
    "InvalidQuestionError",
    "load_groq_config",
    "load_schema_json",
]
