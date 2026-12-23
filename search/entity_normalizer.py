"""Entity extraction, confidence-based typo correction, and normalization.

Behavior by confidence level (configurable via .env):
- High confidence (>= high_confidence, no close tie): auto-normalize.
- Medium confidence (>= medium_confidence) OR ambiguous tie: ask user to confirm.
- Low confidence (< medium_confidence): keep the original term untouched.

Never invents database entities or replaces common English/SQL words.
"""

from dataclasses import dataclass, field
import re
from typing import Callable, List, Optional, Set

from elasticsearch import Elasticsearch

from search.elasticsearch_client import ElasticsearchConfig
from search.fuzzy_search import EntityMatch, search_fuzzy_entities


# Common question, grammar, and schema words that should NOT be treated as entity typos.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "get",
    "give", "has", "have", "how", "in", "is", "it", "list", "many", "me",
    "more", "most", "much", "my", "no", "not", "of", "on", "or", "our",
    "please", "show", "tell", "than", "that", "the", "their", "them", "there",
    "these", "this", "those", "to", "top", "us", "was", "were", "what",
    "when", "where", "which", "who", "whom", "with", "without", "all",
    "each", "every", "find", "fetch", "display", "select", "count", "sum",
    "avg", "average", "total", "sales", "sale", "revenue", "spending",
    "spend", "spent", "price", "prices", "cost", "quantity", "sold", "stock",
    "customer", "customers", "product", "products", "order", "orders",
    "item", "items", "city", "cities", "category", "categories", "status",
    "email", "emails", "name", "names", "date", "dates", "month", "year",
    "day", "today", "yesterday", "last", "first", "best", "worst", "highest",
    "lowest", "greater", "less", "above", "below", "between", "value", "values",
    "report", "data", "records", "rows", "table", "tables", "database",
    "delete", "drop", "update", "insert", "alter", "create", "truncate",
    "grant", "revoke", "remove", "modify", "change", "who", "whose", "number",
    "numbers", "most", "least", "ordered", "bought", "purchased", "earned",
}

AMBIGUITY_MARGIN = 0.08
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")


@dataclass
class EntityCorrection:
    """Tracks one normalized or suggested entity replacement."""

    original_term: str
    matched_value: str
    table_name: str
    column_name: str
    similarity: float
    confidence: str  # "exact", "high", "medium", "ambiguous"
    applied: bool


@dataclass
class AmbiguousMatch:
    """Represents a term that closely matched multiple distinct entities."""

    original_term: str
    candidates: List[EntityMatch]


@dataclass
class NormalizedQuestion:
    """Structured output passed to schema retrieval and Groq SQL generation."""

    original_question: str
    normalized_question: str
    corrections: List[EntityCorrection] = field(default_factory=list)
    pending_confirmations: List[EntityCorrection] = field(default_factory=list)
    ambiguities: List[AmbiguousMatch] = field(default_factory=list)
    unmatched_terms: List[str] = field(default_factory=list)
    matched_tables: Set[str] = field(default_factory=set)
    entity_hints: List[str] = field(default_factory=list)


def extract_candidate_terms(
    question: str,
    schema_terms: Optional[Set[str]] = None,
) -> List[str]:
    """Extract unique meaningful non-stopword terms that may be entity names."""
    skip = set(STOPWORDS)
    if schema_terms:
        skip.update(t.lower() for t in schema_terms)

    seen: Set[str] = set()
    candidates: List[str] = []

    for match in TOKEN_RE.finditer(question):
        token = match.group(0)
        lower = token.lower()
        # Skip short tokens, pure stopwords, and schema keywords.
        if len(lower) < 3 or lower in skip or lower in seen:
            continue
        # Skip alphanumeric IDs/codes like XYZ123 (keep pure letters for typo search).
        if any(ch.isdigit() for ch in token):
            continue
        seen.add(lower)
        candidates.append(token)

    return candidates


def _replace_term(text: str, original_term: str, replacement: str) -> str:
    """Replace `original_term` using word boundaries so unrelated words stay intact."""
    pattern = re.compile(rf"\b{re.escape(original_term)}\b", flags=re.IGNORECASE)
    return pattern.sub(replacement, text, count=1)


def _is_ambiguous(matches: List[EntityMatch]) -> bool:
    """Return True if the top two distinct candidate values are too close to call."""
    if len(matches) < 2:
        return False
    top, second = matches[0], matches[1]
    if top.value.lower() == second.value.lower():
        return False
    return (top.similarity - second.similarity) <= AMBIGUITY_MARGIN


def normalize_question_entities(
    client: Elasticsearch,
    config: ElasticsearchConfig,
    question: str,
    schema_data: Optional[dict] = None,
    confirm_callback: Optional[Callable[[EntityCorrection], bool]] = None,
    choose_callback: Optional[Callable[[AmbiguousMatch], Optional[EntityMatch]]] = None,
) -> NormalizedQuestion:
    """Fuzzy-match entity terms in `question` using Elasticsearch and confidence rules."""
    schema_terms: Set[str] = set()
    if schema_data:
        for tbl, info in schema_data.get("tables", {}).items():
            schema_terms.add(tbl.lower())
            schema_terms.update(tbl.lower().split("_"))
            for col in info.get("columns", []):
                schema_terms.add(col["name"].lower())
                schema_terms.update(col["name"].lower().split("_"))

    terms = extract_candidate_terms(question, schema_terms=schema_terms)
    result = NormalizedQuestion(
        original_question=question,
        normalized_question=question,
    )

    for term in terms:
        matches = search_fuzzy_entities(client, config, term, max_results=5)
        if not matches:
            result.unmatched_terms.append(term)
            continue

        top = matches[0]

        # Exact match (ignoring case) — record entity hint without modifying text.
        if top.similarity == 1.0:
            result.corrections.append(
                EntityCorrection(
                    original_term=term,
                    matched_value=top.value,
                    table_name=top.table_name,
                    column_name=top.column_name,
                    similarity=1.0,
                    confidence="exact",
                    applied=False,
                )
            )
            result.matched_tables.add(top.table_name)
            result.entity_hints.append(
                f"'{top.value}' exists in {top.table_name}.{top.column_name}"
            )
            continue

        # Too low confidence — retain original word untouched.
        if top.similarity < config.medium_confidence:
            result.unmatched_terms.append(term)
            continue

        # Ambiguous close tie between multiple distinct entities.
        if _is_ambiguous(matches):
            close_matches = [
                m for m in matches
                if (top.similarity - m.similarity) <= AMBIGUITY_MARGIN
                and m.similarity >= config.medium_confidence
            ]
            amb = AmbiguousMatch(original_term=term, candidates=close_matches)
            if choose_callback is not None:
                chosen = choose_callback(amb)
                if chosen is not None:
                    result.normalized_question = _replace_term(
                        result.normalized_question, term, chosen.value
                    )
                    result.corrections.append(
                        EntityCorrection(
                            original_term=term,
                            matched_value=chosen.value,
                            table_name=chosen.table_name,
                            column_name=chosen.column_name,
                            similarity=chosen.similarity,
                            confidence="ambiguous",
                            applied=True,
                        )
                    )
                    result.matched_tables.add(chosen.table_name)
                    result.entity_hints.append(
                        f"'{term}' confirmed by user as '{chosen.value}' "
                        f"({chosen.table_name}.{chosen.column_name})"
                    )
                    continue
            result.ambiguities.append(amb)
            continue

        # High confidence — auto-normalize.
        if top.similarity >= config.high_confidence:
            result.normalized_question = _replace_term(
                result.normalized_question, term, top.value
            )
            result.corrections.append(
                EntityCorrection(
                    original_term=term,
                    matched_value=top.value,
                    table_name=top.table_name,
                    column_name=top.column_name,
                    similarity=top.similarity,
                    confidence="high",
                    applied=True,
                )
            )
            result.matched_tables.add(top.table_name)
            result.entity_hints.append(
                f"'{term}' normalized to '{top.value}' "
                f"({top.table_name}.{top.column_name})"
            )
            continue

        # Medium confidence — ask user to confirm before normalizing.
        suggestion = EntityCorrection(
            original_term=term,
            matched_value=top.value,
            table_name=top.table_name,
            column_name=top.column_name,
            similarity=top.similarity,
            confidence="medium",
            applied=False,
        )
        if confirm_callback is not None and confirm_callback(suggestion):
            suggestion.applied = True
            result.normalized_question = _replace_term(
                result.normalized_question, term, top.value
            )
            result.corrections.append(suggestion)
            result.matched_tables.add(top.table_name)
            result.entity_hints.append(
                f"'{term}' confirmed by user as '{top.value}' "
                f"({top.table_name}.{top.column_name})"
            )
        else:
            result.pending_confirmations.append(suggestion)

    return result
