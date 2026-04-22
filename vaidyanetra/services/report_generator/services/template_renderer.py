"""
Template-based formatting for structured regulatory reports.

Provides consistent formatting of report sections using predefined
templates. Supports rendering structured report data into formatted
text blocks for both JSON responses and PDF content.
"""

from __future__ import annotations

from typing import Any, Optional

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.report_generator.schemas import (
    NonCompliance,
    Observation,
    Recommendation,
    ReportSummary,
    SeverityLevel,
    StructuredReport,
)

logger = get_logger(__name__)


# -- Section templates --------------------------------------------------------

_SUMMARY_TEMPLATE = """EXECUTIVE SUMMARY
{'=' * 60}
{facility_line}Inspection Date: {inspection_date}
Inspector: {inspector_name}

{overall_assessment}

Statistics:
  - Total Observations: {total_observations}
  - Non-Compliance Findings: {total_non_compliances}
  - Critical Findings: {critical_findings}
  - Compliance Score: {compliance_score}
"""

_OBSERVATION_TEMPLATE = """  [{observation_id}] Category: {category}
    Description: {description}
    {location_line}{evidence_line}"""

_NON_COMPLIANCE_TEMPLATE = """  [{finding_id}] Severity: {severity}
    Description: {description}
    {regulation_line}{evidence_line}{action_line}"""

_RECOMMENDATION_TEMPLATE = """  [{recommendation_id}] Priority: {priority}
    Description: {description}
    {timeline_line}{related_line}"""


# -- Public API ---------------------------------------------------------------


def render_report_text(report: StructuredReport) -> str:
    """
    Render a :class:`StructuredReport` into a formatted plain-text
    representation suitable for logging, display, or embedding in
    other documents.

    Args:
        report: The structured report to render.

    Returns:
        Formatted plain-text report string.
    """
    sections: list[str] = []

    # -- Summary
    summary = report.summary
    facility_line = (
        f"Facility: {summary.facility_name}\n" if summary.facility_name else ""
    )
    compliance = (
        f"{summary.compliance_score:.1f}%" if summary.compliance_score is not None
        else "N/A"
    )
    sections.append(
        f"EXECUTIVE SUMMARY\n{'=' * 60}\n"
        f"{facility_line}"
        f"Inspection Date: {summary.inspection_date or 'N/A'}\n"
        f"Inspector: {summary.inspector_name or 'N/A'}\n\n"
        f"{summary.overall_assessment}\n\n"
        f"Statistics:\n"
        f"  - Total Observations: {summary.total_observations}\n"
        f"  - Non-Compliance Findings: {summary.total_non_compliances}\n"
        f"  - Critical Findings: {summary.critical_findings}\n"
        f"  - Compliance Score: {compliance}"
    )

    # -- Observations
    if report.observations:
        obs_lines = [f"\nOBSERVATIONS\n{'-' * 60}"]
        for obs in report.observations:
            location_line = f"    Location: {obs.location}\n" if obs.location else ""
            evidence_line = f"    Evidence: {obs.evidence}\n" if obs.evidence else ""
            obs_lines.append(
                f"\n  [{obs.observation_id}] Category: {obs.category}\n"
                f"    Description: {obs.description}\n"
                f"{location_line}{evidence_line}"
            )
        sections.append("".join(obs_lines))

    # -- Non-compliances
    if report.non_compliances:
        nc_lines = [f"\nNON-COMPLIANCE FINDINGS\n{'-' * 60}"]
        for nc in report.non_compliances:
            reg_line = (
                f"    Regulation: {nc.regulation_reference}\n"
                if nc.regulation_reference else ""
            )
            evidence_line = f"    Evidence: {nc.evidence}\n" if nc.evidence else ""
            action_line = (
                f"    Required Action: {nc.required_action}\n"
                if nc.required_action else ""
            )
            nc_lines.append(
                f"\n  [{nc.finding_id}] Severity: {nc.severity.value.upper()}\n"
                f"    Description: {nc.description}\n"
                f"{reg_line}{evidence_line}{action_line}"
            )
        sections.append("".join(nc_lines))

    # -- Recommendations
    if report.recommendations:
        rec_lines = [f"\nRECOMMENDATIONS\n{'-' * 60}"]
        for rec in report.recommendations:
            timeline_line = (
                f"    Timeline: {rec.timeline}\n" if rec.timeline else ""
            )
            related_line = (
                f"    Related Finding: {rec.related_finding_id}\n"
                if rec.related_finding_id else ""
            )
            rec_lines.append(
                f"\n  [{rec.recommendation_id}] Priority: {rec.priority.upper()}\n"
                f"    Description: {rec.description}\n"
                f"{timeline_line}{related_line}"
            )
        sections.append("".join(rec_lines))

    # -- Footer
    sections.append(
        f"\n{'=' * 60}\n"
        f"Report ID: {report.report_id}\n"
        f"Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"Model: {report.model_used or 'N/A'}\n"
        f"Confidence: {report.confidence_score:.1% if report.confidence_score else 'N/A'}"
    )

    return "\n".join(sections)


def apply_template_defaults(
    report_data: dict[str, Any],
    facility_name: str | None = None,
    inspection_date: str | None = None,
    inspector_name: str | None = None,
) -> dict[str, Any]:
    """
    Apply template defaults and fill in missing metadata fields.

    This ensures consistent report structure even when the LLM omits
    certain fields.

    Args:
        report_data: Raw report data dict from the LLM engine.
        facility_name: Override facility name.
        inspection_date: Override inspection date.
        inspector_name: Override inspector name.

    Returns:
        Updated report data dict with defaults applied.
    """
    summary = report_data.get("summary", {})

    if facility_name and not summary.get("facility_name"):
        summary["facility_name"] = facility_name
    if inspection_date and not summary.get("inspection_date"):
        summary["inspection_date"] = inspection_date
    if inspector_name and not summary.get("inspector_name"):
        summary["inspector_name"] = inspector_name

    # Ensure required summary fields
    if "overall_assessment" not in summary:
        summary["overall_assessment"] = "Inspection report generated from field notes."
    if "total_observations" not in summary:
        summary["total_observations"] = len(report_data.get("observations", []))
    if "total_non_compliances" not in summary:
        summary["total_non_compliances"] = len(
            report_data.get("non_compliances", [])
        )

    report_data["summary"] = summary

    # Ensure lists exist
    report_data.setdefault("observations", [])
    report_data.setdefault("non_compliances", [])
    report_data.setdefault("recommendations", [])

    return report_data
