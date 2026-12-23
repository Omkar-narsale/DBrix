"""Business question classification for DBrix Phase 5.

Routes simple questions through the existing Phases 2–4 Text-to-SQL pipeline
and sends analytical / root-cause questions through the Phase 5 intelligence
engine without over-engineering basic lookups.
"""

from dataclasses import dataclass
from enum import Enum
import re


class QuestionIntent(str, Enum):
    BASIC_RETRIEVAL = "basic_retrieval"
    AGGREGATION_COMPARISON = "aggregation_comparison"
    TREND_ANALYSIS = "trend_analysis"
    ROOT_CAUSE_INVESTIGATION = "root_cause_investigation"
    BUSINESS_PERFORMANCE = "business_performance"


@dataclass(frozen=True)
class QuestionClassification:
    intent: QuestionIntent
    metric_focus: str  # "revenue", "orders", "aov", "customers", "products", "general"
    granularity: str   # "monthly", "weekly", "auto"
    reason: str


_ROOT_CAUSE_PATTERNS = (
    re.compile(r"\bwhy\s+(did|is|are|has|have|was|were)\b", re.IGNORECASE),
    re.compile(r"\broot\s+cause\b", re.IGNORECASE),
    re.compile(r"\b(major\s+|main\s+|key\s+)?contributors?\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+(caused|drove|explains?)\b", re.IGNORECASE),
    re.compile(r"\b(reason|reasons)\s+(for|behind)\b", re.IGNORECASE),
    re.compile(r"\b(declin(?:e|ed|ing)|drop(?:ped|ping)?|decreas(?:e|ed|ing)|fell|fall(?:ing)?)\b.*\b(why|cause|contributor|which|customer|region|product|city)\b", re.IGNORECASE),
    re.compile(r"\b(which\s+customers?|customers?)\b.*\b(reduc(?:e|ed|ing)|declin(?:e|ed|ing)|drop(?:ped)?|less|fewer|stopped)\b", re.IGNORECASE),
    re.compile(r"\b(which\s+(?:region|city|product|category))\b.*\b(declin(?:e|ed|ing)|drop(?:ped)?|decreas(?:e|ed|ing)|down)\b", re.IGNORECASE),
    re.compile(r"\borders?\s+(?:are\s+)?increasing\b.*\brevenue\s+(?:is\s+)?decreasing\b", re.IGNORECASE),
    re.compile(r"\bcompare\b.*\b(period|month|week|sales|revenue)\b", re.IGNORECASE),
)

_TREND_PATTERNS = (
    re.compile(r"\b(trend|trends|over\s+time|time\s+series)\b", re.IGNORECASE),
    re.compile(r"\b(monthly|weekly|month[- ]over[- ]month|week[- ]over[- ]week|mom|wow)\b", re.IGNORECASE),
    re.compile(r"\b(growth|progression|by\s+month|by\s+week)\b", re.IGNORECASE),
)

_PERFORMANCE_PATTERNS = (
    re.compile(r"\bbusiness\s+performance\b", re.IGNORECASE),
    re.compile(r"\boverall\s+(performance|summary|health|sales\s+report|report|metrics?)\b", re.IGNORECASE),
    re.compile(r"\bkey\s+metrics?\b|\bkpis?\b", re.IGNORECASE),
    re.compile(r"\bexecutive\s+summary\b", re.IGNORECASE),
    re.compile(r"\bhow\s+is\s+(the\s+)?business\b", re.IGNORECASE),
)

_AGG_PATTERNS = (
    re.compile(r"\b(total\s+(?:sales|revenue|orders?)|average\s+order\s+value|\baov\b)\b", re.IGNORECASE),
    re.compile(r"\b(most\s+revenue|highest\s+revenue|top[- ]selling|best[- ]selling|top\s+\d+\s+products?)\b", re.IGNORECASE),
    re.compile(r"\b(regional|region[- ]wise|city[- ]wise)\s+(sales|revenue)\b", re.IGNORECASE),
    re.compile(r"\bsales\s+by\s+(region|city|product|category)\b", re.IGNORECASE),
    re.compile(r"\brevenue\s+by\s+(region|city|product|category)\b", re.IGNORECASE),
)

# Queries clearly asking for simple rows (avoid routing to heavy investigation).
_BASIC_OVERRIDE_PATTERNS = (
    re.compile(r"^\s*(show|list|get|fetch|display)\s+(all\s+)?(customers?|products?|orders?|items?)\b", re.IGNORECASE),
)


def _detect_metric_focus(text: str) -> str:
    lower = text.lower()
    if "average order value" in lower or re.search(r"\baov\b", lower):
        return "aov"
    if "customer" in lower and ("declin" in lower or "reduc" in lower or "spend" in lower):
        return "customers"
    if "region" in lower or "city" in lower:
        return "region"
    if "product" in lower or "category" in lower:
        return "products"
    if "order" in lower and "revenue" not in lower and "sales" not in lower:
        return "orders"
    if any(k in lower for k in ("sales", "revenue", "spend", "earning", "income")):
        return "revenue"
    return "general"


def _detect_granularity(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("week", "weekly", "wow")):
        return "weekly"
    if any(k in lower for k in ("month", "monthly", "mom")):
        return "monthly"
    return "auto"


def classify_question(question: str) -> QuestionClassification:
    """Classify a natural-language question into one of five DBrix intents."""
    cleaned = (question or "").strip()
    metric_focus = _detect_metric_focus(cleaned)
    granularity = _detect_granularity(cleaned)

    for pattern in _ROOT_CAUSE_PATTERNS:
        if pattern.search(cleaned):
            return QuestionClassification(
                intent=QuestionIntent.ROOT_CAUSE_INVESTIGATION,
                metric_focus=metric_focus,
                granularity=granularity,
                reason="Question asks to explain a metric change, compare periods, or identify contributors.",
            )

    for pattern in _PERFORMANCE_PATTERNS:
        if pattern.search(cleaned):
            return QuestionClassification(
                intent=QuestionIntent.BUSINESS_PERFORMANCE,
                metric_focus=metric_focus,
                granularity=granularity,
                reason="Question asks for an overall business performance summary.",
            )

    for pattern in _TREND_PATTERNS:
        if pattern.search(cleaned):
            return QuestionClassification(
                intent=QuestionIntent.TREND_ANALYSIS,
                metric_focus=metric_focus,
                granularity=granularity,
                reason="Question asks for metric changes over time (monthly/weekly trend).",
            )

    # Check basic listing override before aggregation so "List all products..." stays fast.
    has_revenue_or_agg = any(p.search(cleaned) for p in _AGG_PATTERNS)
    if not has_revenue_or_agg and any(p.search(cleaned) for p in _BASIC_OVERRIDE_PATTERNS):
        return QuestionClassification(
            intent=QuestionIntent.BASIC_RETRIEVAL,
            metric_focus=metric_focus,
            granularity=granularity,
            reason="Straightforward data retrieval request.",
        )

    if has_revenue_or_agg:
        return QuestionClassification(
            intent=QuestionIntent.AGGREGATION_COMPARISON,
            metric_focus=metric_focus,
            granularity=granularity,
            reason="Analytical aggregation or ranking question.",
        )

    return QuestionClassification(
        intent=QuestionIntent.BASIC_RETRIEVAL,
        metric_focus=metric_focus,
        granularity=granularity,
        reason="No analytical investigation pattern detected; using standard Text-to-SQL.",
    )
