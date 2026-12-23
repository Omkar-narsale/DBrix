"""Business Intelligence & Root Cause Investigation package for DBrix Phase 5."""

from intelligence.insight_generator import (
    format_insight_report,
    format_investigation_details,
)
from intelligence.investigation_planner import (
    InvestigationPlan,
    InvestigationStep,
    build_investigation_plan,
)
from intelligence.metric_analyzer import (
    MetricAnalyzer,
    MetricQueryOutcome,
    SchemaRoles,
    discover_schema_roles,
    safe_pct_change,
)
from intelligence.question_classifier import (
    QuestionClassification,
    QuestionIntent,
    classify_question,
)
from intelligence.result_verifier import VerificationReport, verify_investigation
from intelligence.root_cause_analyzer import (
    ContributorImpact,
    InvestigationEvidence,
    PeriodWindow,
    StatusRevenueSplit,
    build_status_split,
    detect_assumed_direction,
    run_investigation,
)

__all__ = [
    "QuestionIntent",
    "QuestionClassification",
    "classify_question",
    "SchemaRoles",
    "MetricQueryOutcome",
    "MetricAnalyzer",
    "discover_schema_roles",
    "safe_pct_change",
    "InvestigationStep",
    "InvestigationPlan",
    "build_investigation_plan",
    "PeriodWindow",
    "StatusRevenueSplit",
    "ContributorImpact",
    "InvestigationEvidence",
    "build_status_split",
    "detect_assumed_direction",
    "run_investigation",
    "VerificationReport",
    "verify_investigation",
    "format_insight_report",
    "format_investigation_details",
]
