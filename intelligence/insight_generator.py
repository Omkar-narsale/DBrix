"""Clean, concise terminal reporting + on-demand `details` view for Phase 5.

Default output stays short and readable (no full SQL dumps):
1. Direct answer (including premise correction when user assumption is wrong)
2. Main numerical result (Gross vs Delivered clearly separated)
3. 2–4 key supporting findings
4. Data limitations
5. Query count & validation status + hint to run `details`

Full SQL queries, raw verification checks, and positive vs negative contributor
tables are shown only when the user enters `details`.
"""

import textwrap
from typing import List

from intelligence.result_verifier import VerificationReport
from intelligence.root_cause_analyzer import InvestigationEvidence


WRAP_WIDTH = 86


def format_insight_report(
    evidence: InvestigationEvidence,
    verification: VerificationReport,
) -> str:
    """Format the concise default terminal business answer."""
    lines: List[str] = ["", "=" * 68, "DBrix Business Intelligence Summary", "=" * 68]

    # 1. Direct answer
    lines.append("\nAnswer:")
    answer = verification.direct_answer or "No matching records found for this analysis."
    for wrapped in textwrap.wrap(answer, width=WRAP_WIDTH):
        lines.append(f"  {wrapped}")

    # 2. Main numerical result (explicit period & Gross vs Delivered split)
    if evidence.current_period and evidence.previous_period:
        label = (
            "Monthly"
            if evidence.period_mode == "monthly"
            else ("7-Day Window (NOT monthly)" if evidence.period_mode == "weekly" else "Short Split (NOT monthly)")
        )
        lines.append(f"\nPeriod Compared ({label}):")
        lines.append(
            f"  Previous : {evidence.previous_period.start_date} to {evidence.previous_period.end_date}"
        )
        lines.append(
            f"  Current  : {evidence.current_period.start_date} to {evidence.current_period.end_date}"
        )

    # 3. Two to four key supporting findings
    findings: List[str] = list(verification.verified_facts[:3])
    if verification.positive_factors:
        findings.append(f"Top positive mover: {verification.positive_factors[0]}")
    if verification.negative_factors and len(findings) < 4:
        findings.append(f"Top negative mover: {verification.negative_factors[0]}")

    if findings:
        lines.append("\nKey Findings:")
        for item in findings[:4]:
            lines.append(f"  - {item}")

    # 4. Data limitations (concise, deduplicated)
    seen = set()
    lims: List[str] = []
    for note in verification.unsupported_assumptions:
        if note not in seen:
            seen.add(note)
            lims.append(note)
    if lims:
        lines.append("\nLimitations:")
        for note in lims[:4]:
            lines.append(f"  - {note}")

    # 5. Query count & validation status
    unique_count = sum(1 for q in evidence.queries_used if not q.cached)
    cached_count = sum(1 for q in evidence.queries_used if q.cached)
    status = "PASSED" if verification.is_verified else "CHECK WARNINGS"
    lines.append(
        f"\nQueries: {unique_count} executed ({cached_count} cached) | "
        f"Validation: {status} | Type 'details' for SQL & breakdown."
    )
    lines.append("=" * 68 + "\n")
    return "\n".join(lines)


def format_investigation_details(
    evidence: InvestigationEvidence,
    verification: VerificationReport,
) -> str:
    """Format full SQL queries, verification checks, and contributor breakdown."""
    lines: List[str] = ["", "=" * 68, "DBrix Detailed Investigation Breakdown", "=" * 68]

    # Positive vs negative contributors
    lines.append("\nPositive Contributors (Revenue Increased):")
    if verification.positive_factors:
        for f in verification.positive_factors:
            lines.append(f"  + {f}")
    else:
        lines.append("  (None)")

    lines.append("\nNegative Contributors (Revenue Decreased):")
    if verification.negative_factors:
        for f in verification.negative_factors:
            lines.append(f"  - {f}")
    else:
        lines.append("  (None)")

    # Verification checks & warnings
    lines.append("\nIndependent Verification Checks:")
    for chk in verification.checks_passed:
        lines.append(f"  [OK] {chk}")
    for warn in verification.warnings:
        lines.append(f"  [WARN] {warn}")

    # Assumptions & limitations
    lines.append("\nAssumptions & Data Limitations:")
    seen = set()
    for note in list(evidence.assumptions) + list(verification.unsupported_assumptions):
        if note not in seen:
            seen.add(note)
            lines.append(f"  - {note}")

    # Individual SQL queries & compact result preview
    lines.append("\nIndividual Investigation Queries:")
    for idx, q in enumerate(evidence.queries_used, start=1):
        status = "CACHED" if q.cached else ("OK" if q.result.success else "FAILED")
        lines.append(f"\n  {idx}. [{q.metric_name} | {status} | {q.result.row_count} row(s)]")
        for sql_line in textwrap.wrap(q.sql, width=WRAP_WIDTH - 5):
            lines.append(f"     {sql_line}")
        if q.result.success and q.result.rows:
            preview = q.result.rows[:3]
            for row in preview:
                compact = ", ".join(f"{k}={v}" for k, v in row.items())
                lines.append(f"     -> {compact}")
            if len(q.result.rows) > 3:
                lines.append(f"     -> ... ({len(q.result.rows) - 3} more row(s))")
        elif not q.result.success:
            lines.append(f"     -> Error: {q.result.error}")

    lines.append("\n" + "=" * 68 + "\n")
    return "\n".join(lines)
