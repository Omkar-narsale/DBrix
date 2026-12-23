"""Bounded investigation planner for DBrix Phase 5.

Determines which analytical dimensions should be queried for a question,
prevents redundant queries, limits investigation depth & query budget, and
stops cleanly when sufficient evidence is gathered.
"""

from dataclasses import dataclass, field
from typing import List

from intelligence.metric_analyzer import SchemaRoles
from intelligence.question_classifier import QuestionClassification, QuestionIntent


@dataclass
class InvestigationStep:
    step_name: str
    dimension: str  # "coverage", "kpis", "status", "product", "category", "region", "customer", "trend"
    description: str


@dataclass
class InvestigationPlan:
    intent: QuestionIntent
    max_queries: int
    steps: List[InvestigationStep] = field(default_factory=list)
    skipped_dimensions: List[str] = field(default_factory=list)


def build_investigation_plan(
    classification: QuestionClassification,
    roles: SchemaRoles,
    max_queries: int = 12,
) -> InvestigationPlan:
    """Create a minimal, bounded plan tailored to the question and schema."""
    steps: List[InvestigationStep] = []
    skipped: List[str] = []

    if classification.intent == QuestionIntent.TREND_ANALYSIS:
        if roles.order_date_col:
            steps.append(InvestigationStep("date_coverage", "coverage", "Checking available date range"))
            steps.append(InvestigationStep("trend", "trend", f"Calculating {classification.granularity} trend"))
        else:
            skipped.append("No date column found in schema for trend analysis.")
        return InvestigationPlan(classification.intent, max_queries, steps, skipped)

    if classification.intent == QuestionIntent.BUSINESS_PERFORMANCE:
        if roles.order_date_col:
            steps.append(InvestigationStep("date_coverage", "coverage", "Checking available date range"))
        steps.append(InvestigationStep("core_kpis", "kpis", "Calculating core KPIs (revenue, orders, AOV)"))
        if roles.order_status_col:
            steps.append(InvestigationStep("status_breakdown", "status", "Breaking down orders by status"))
        if roles.product_table and roles.product_name_col:
            steps.append(InvestigationStep("product_sales", "product", "Analysing product revenue"))
        if roles.customer_table and roles.region_col:
            steps.append(InvestigationStep("regional_sales", "region", "Analysing regional/city sales"))
        return InvestigationPlan(classification.intent, max_queries, steps, skipped)

    # Full Root Cause Investigation plan (bounded by max_queries & schema support)
    if roles.order_date_col:
        steps.append(InvestigationStep("date_coverage", "coverage", "Checking available date range"))
    else:
        skipped.append("No date column available for period-over-period comparison.")

    steps.append(InvestigationStep("period_kpis", "kpis", "Comparing current vs previous period KPIs"))

    if roles.order_status_col:
        steps.append(InvestigationStep("status_breakdown", "status", "Checking order status mix"))

    if roles.product_table and roles.product_name_col:
        steps.append(InvestigationStep("product_comparison", "product", "Analysing product performance"))
    else:
        skipped.append("Product dimension unavailable in schema.")

    if roles.product_table and roles.category_col:
        steps.append(InvestigationStep("category_comparison", "category", "Analysing category performance"))
    else:
        skipped.append("Category dimension unavailable in schema.")

    if roles.customer_table and roles.region_col:
        steps.append(InvestigationStep("region_comparison", "region", "Analysing regional performance"))
    else:
        skipped.append("Region/city dimension unavailable in schema.")

    if roles.customer_table and roles.customer_name_col:
        steps.append(InvestigationStep("customer_comparison", "customer", "Analysing customer purchase changes"))
    else:
        skipped.append("Customer dimension unavailable in schema.")

    return InvestigationPlan(
        intent=classification.intent,
        max_queries=max_queries,
        steps=steps[:max_queries],
        skipped_dimensions=skipped,
    )
