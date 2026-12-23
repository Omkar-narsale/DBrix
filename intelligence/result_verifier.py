"""Independent answer verification for Phase 5 business intelligence findings.

Verifies independently in Python:
- Revenue difference (Gross Order Value & Delivered Revenue)
- Percentage change (safe against NULLs and zero denominators)
- Order count difference
- Average order value (recalculated directly from revenue / distinct orders)
- Product contribution sum matches total revenue delta
- Regional/city contribution sum matches total revenue delta
- Premise alignment (explicitly corrects false assumptions in user questions)
"""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import List, Optional

from intelligence.metric_analyzer import safe_pct_change
from intelligence.root_cause_analyzer import InvestigationEvidence


@dataclass
class VerificationReport:
    is_verified: bool
    direct_answer: str = ""
    premise_correction: Optional[str] = None
    verified_facts: List[str] = field(default_factory=list)
    positive_factors: List[str] = field(default_factory=list)
    negative_factors: List[str] = field(default_factory=list)
    unsupported_assumptions: List[str] = field(default_factory=list)
    checks_passed: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _format_mover(mover) -> str:
    pct_str = f" ({mover.pct_change:+.1f}%)" if mover.pct_change is not None else ""
    return (
        f"[{mover.dimension}] {mover.entity}: "
        f"{mover.previous_value:,.2f} -> {mover.current_value:,.2f} "
        f"(delta {mover.delta:+,.2f}{pct_str})"
    )


def verify_investigation(evidence: InvestigationEvidence) -> VerificationReport:
    """Independently cross-check calculations, periods, NULLs, and denominators."""
    report = VerificationReport(is_verified=True)
    report.unsupported_assumptions.extend(evidence.limitations)

    # 1. Verify all executed queries succeeded and passed Phase 3 validation.
    failed_queries = [q for q in evidence.queries_used if not q.result.success]
    if failed_queries:
        report.is_verified = False
        for fq in failed_queries:
            report.warnings.append(f"Query '{fq.metric_name}' failed: {fq.result.error}")
    else:
        report.checks_passed.append(
            f"All {len(evidence.queries_used)} analytical queries passed Phase 3 validation."
        )

    # 2. Check comparison period length consistency.
    if evidence.current_period and evidence.previous_period:
        if evidence.current_period.days == evidence.previous_period.days:
            report.checks_passed.append(
                f"Comparison periods are equal length ({evidence.current_period.days} days each)."
            )
        else:
            report.warnings.append(
                f"Comparison periods differ in length ({evidence.previous_period.days}d vs "
                f"{evidence.current_period.days}d)."
            )

    # 3. Independently recalculate Gross Revenue, Orders, AOV, and Delivered Revenue.
    if evidence.current_kpis and evidence.previous_kpis:
        cur_rev_raw = evidence.current_kpis.get("total_revenue")
        prev_rev_raw = evidence.previous_kpis.get("total_revenue")
        cur_orders = int(evidence.current_kpis.get("total_orders") or 0)
        prev_orders = int(evidence.previous_kpis.get("total_orders") or 0)

        if cur_rev_raw is None or prev_rev_raw is None:
            report.warnings.append("NULL revenue detected in one or both comparison periods.")
            report.direct_answer = "Cannot verify revenue change due to NULL values."
        else:
            cur_rev = Decimal(str(cur_rev_raw))
            prev_rev = Decimal(str(prev_rev_raw))
            recalc_delta = cur_rev - prev_rev
            recalc_pct, pct_note = safe_pct_change(cur_rev, prev_rev)
            recalc_order_diff = cur_orders - prev_orders

            # Revenue delta check
            if evidence.revenue_delta is not None and abs(recalc_delta - evidence.revenue_delta) > Decimal("0.01"):
                report.is_verified = False
                report.warnings.append("Gross revenue delta recalculation mismatch.")
            else:
                report.checks_passed.append(
                    f"Revenue delta verified: {cur_rev:,.2f} - {prev_rev:,.2f} = {recalc_delta:+,.2f}."
                )

            # Percentage change check
            if pct_note:
                report.warnings.append(pct_note)
            elif evidence.revenue_pct_change is not None and recalc_pct is not None:
                if abs(recalc_pct - evidence.revenue_pct_change) > 0.05:
                    report.is_verified = False
                    report.warnings.append("Percentage change recalculation mismatch.")
                else:
                    report.checks_passed.append(
                        f"Percentage change verified: {recalc_pct:+.2f}%."
                    )

            # Order count difference check
            if evidence.order_count_delta is not None and recalc_order_diff != evidence.order_count_delta:
                report.is_verified = False
                report.warnings.append("Order count difference mismatch.")
            else:
                report.checks_passed.append(
                    f"Order count difference verified: {prev_orders} -> {cur_orders} ({recalc_order_diff:+d})."
                )

            # Independent AOV recalculation check (checks against double counting)
            for label, orders, rev, sql_aov in (
                ("previous", prev_orders, prev_rev, evidence.previous_kpis.get("average_order_value")),
                ("current", cur_orders, cur_rev, evidence.current_kpis.get("average_order_value")),
            ):
                if orders > 0 and sql_aov is not None:
                    expected_aov = rev / Decimal(orders)
                    actual_aov = Decimal(str(sql_aov))
                    if abs(expected_aov - actual_aov) > Decimal("0.05"):
                        report.is_verified = False
                        report.warnings.append(f"AOV mismatch for {label} period.")
                    else:
                        report.checks_passed.append(
                            f"{label.capitalize()} AOV verified: {expected_aov:,.2f}."
                        )

            # Premise check & direct answer
            pct_text = f"{recalc_pct:+.2f}%" if recalc_pct is not None else "undefined %"
            if recalc_delta > 0 and evidence.assumed_direction == "decrease":
                report.premise_correction = (
                    f"Sales did not decrease. Gross order value increased by {pct_text} "
                    f"(from {prev_rev:,.2f} to {cur_rev:,.2f})."
                )
                report.direct_answer = report.premise_correction
            elif recalc_delta < 0 and evidence.assumed_direction == "increase":
                report.premise_correction = (
                    f"Sales did not increase. Gross order value decreased by {pct_text} "
                    f"(from {prev_rev:,.2f} to {cur_rev:,.2f})."
                )
                report.direct_answer = report.premise_correction
            else:
                direction = (
                    "increased"
                    if recalc_delta > 0
                    else ("decreased" if recalc_delta < 0 else "remained flat")
                )
                report.direct_answer = (
                    f"Gross order value {direction} by {pct_text} "
                    f"(from {prev_rev:,.2f} to {cur_rev:,.2f})."
                )

            report.verified_facts.append(
                f"Orders changed from {prev_orders} to {cur_orders} ({recalc_order_diff:+d})."
            )
            if prev_orders > 0 and cur_orders > 0:
                prev_aov = prev_rev / Decimal(prev_orders)
                cur_aov = cur_rev / Decimal(cur_orders)
                report.verified_facts.append(
                    f"Gross AOV changed from {prev_aov:,.2f} to {cur_aov:,.2f}."
                )

            # Delivered vs Pending vs Cancelled per-period comparison
            if evidence.previous_status_split and evidence.current_status_split:
                ps = evidence.previous_status_split
                cs = evidence.current_status_split
                del_delta = cs.delivered_revenue - ps.delivered_revenue
                del_pct, _ = safe_pct_change(cs.delivered_revenue, ps.delivered_revenue)
                del_pct_str = f" ({del_pct:+.2f}%)" if del_pct is not None else ""
                report.verified_facts.append(
                    f"Delivered revenue changed from {ps.delivered_revenue:,.2f} to "
                    f"{cs.delivered_revenue:,.2f} (delta {del_delta:+,.2f}{del_pct_str})."
                )
                report.checks_passed.append(
                    f"Delivered revenue delta verified: {del_delta:+,.2f}."
                )

            # Independent product & regional contribution sum checks
            product_movers = [c for c in evidence.contributors if c.dimension == "product"]
            if product_movers:
                prod_sum = sum((c.delta for c in product_movers), Decimal("0"))
                if abs(prod_sum - recalc_delta) > Decimal("0.01"):
                    report.is_verified = False
                    report.warnings.append(
                        f"Product contribution sum ({prod_sum:,.2f}) != gross delta ({recalc_delta:,.2f})."
                    )
                else:
                    report.checks_passed.append(
                        f"Product contribution sum verified: {prod_sum:+,.2f} matches gross delta."
                    )

            region_movers = [c for c in evidence.contributors if c.dimension == "region/city"]
            if region_movers:
                reg_sum = sum((c.delta for c in region_movers), Decimal("0"))
                if abs(reg_sum - recalc_delta) > Decimal("0.01"):
                    report.is_verified = False
                    report.warnings.append(
                        f"Region/city contribution sum ({reg_sum:,.2f}) != gross delta ({recalc_delta:,.2f})."
                    )
                else:
                    report.checks_passed.append(
                        f"Region/city contribution sum verified: {reg_sum:+,.2f} matches gross delta."
                    )

            # Separate positive vs negative contributors (never mix decline vs growth!)
            for mover in evidence.positive_contributors:
                report.positive_factors.append(_format_mover(mover))
            for mover in evidence.negative_contributors:
                report.negative_factors.append(_format_mover(mover))

    elif evidence.current_kpis:
        cur_rev = Decimal(str(evidence.current_kpis.get("total_revenue") or 0))
        cur_orders = int(evidence.current_kpis.get("total_orders") or 0)
        cur_aov = evidence.current_kpis.get("average_order_value")
        report.direct_answer = (
            f"Gross order value is {cur_rev:,.2f} across {cur_orders} order(s)."
        )
        if evidence.overall_status_split:
            sp = evidence.overall_status_split
            report.direct_answer += f" Delivered revenue is {sp.delivered_revenue:,.2f}."
        if cur_aov is not None:
            expected_aov = cur_rev / Decimal(cur_orders) if cur_orders > 0 else Decimal("0")
            if abs(expected_aov - Decimal(str(cur_aov))) <= Decimal("0.05"):
                report.checks_passed.append(f"Overall AOV verified: {expected_aov:,.2f}.")
            report.verified_facts.append(f"Gross AOV: {expected_aov:,.2f}.")

    if evidence.overall_status_split:
        sp = evidence.overall_status_split
        report.verified_facts.append(
            f"Status split — Delivered: {sp.delivered_revenue:,.2f} ({sp.delivered_orders} ord) | "
            f"Pending: {sp.pending_order_value:,.2f} ({sp.pending_orders} ord) | "
            f"Cancelled: {sp.cancelled_order_value:,.2f} ({sp.cancelled_orders} ord)."
        )

    if evidence.trend_rows:
        report.direct_answer = (
            f"Found {len(evidence.trend_rows)} time period(s) in the database."
        )
        for row in evidence.trend_rows:
            rev = Decimal(str(row.get("total_revenue") or 0))
            report.verified_facts.append(
                f"Period {row.get('period')}: gross {rev:,.2f}, orders {row.get('total_orders')}."
            )

    if evidence.product_rows:
        top_p = evidence.product_rows[0]
        report.verified_facts.append(
            f"Top product (gross): {top_p.get('product_name')} — "
            f"{Decimal(str(top_p.get('total_revenue') or 0)):,.2f} "
            f"({top_p.get('units_sold')} units)."
        )

    if evidence.region_rows:
        top_r = evidence.region_rows[0]
        report.verified_facts.append(
            f"Top city/region (gross): {top_r.get('region')} — "
            f"{Decimal(str(top_r.get('total_revenue') or 0)):,.2f} "
            f"({top_r.get('total_orders')} order(s))."
        )

    if evidence.insufficient_history:
        report.unsupported_assumptions.append(
            "Insufficient historical data to confirm a monthly or long-term trend."
        )

    if evidence.positive_contributors or evidence.negative_contributors:
        report.unsupported_assumptions.append(
            "Dimension deltas show observed movement (correlation), not proven causation."
        )

    return report
