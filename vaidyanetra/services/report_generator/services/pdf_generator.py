"""
PDF generation for structured regulatory reports.

Uses FPDF2 to render the structured report sections into a
professional PDF document suitable for regulatory submission.
"""

from __future__ import annotations

import io
from typing import Any

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.report_generator.schemas import StructuredReport

logger = get_logger(__name__)


def generate_pdf(
    report: StructuredReport,
    font_family: str = "Helvetica",
    font_size: int = 11,
    margin_mm: int = 20,
) -> bytes:
    """
    Render a :class:`StructuredReport` as a PDF document.

    Args:
        report: The structured report to render.
        font_family: PDF font family name.
        font_size: Base font size for body text.
        margin_mm: Page margin in millimetres.

    Returns:
        PDF file content as bytes.
    """
    from fpdf import FPDF

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=margin_mm)
    pdf.set_margins(margin_mm, margin_mm, margin_mm)
    pdf.add_page()

    # -- Title
    pdf.set_font(font_family, "B", font_size + 6)
    pdf.cell(0, 12, "Regulatory Inspection Report", ln=True, align="C")
    pdf.ln(4)

    # -- Report metadata
    pdf.set_font(font_family, "", font_size - 1)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Report ID: {report.report_id}", ln=True)
    pdf.cell(
        0, 6,
        f"Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}",
        ln=True,
    )
    if report.model_used:
        pdf.cell(0, 6, f"Model: {report.model_used}", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)

    # -- Executive Summary
    _section_heading(pdf, font_family, font_size, "1. Executive Summary")

    summary = report.summary
    if summary.facility_name:
        _label_value(pdf, font_family, font_size, "Facility", summary.facility_name)
    if summary.inspection_date:
        _label_value(pdf, font_family, font_size, "Inspection Date", summary.inspection_date)
    if summary.inspector_name:
        _label_value(pdf, font_family, font_size, "Inspector", summary.inspector_name)

    pdf.set_font(font_family, "", font_size)
    pdf.multi_cell(0, 6, summary.overall_assessment)
    pdf.ln(3)

    # Stats row
    pdf.set_font(font_family, "I", font_size - 1)
    stats = (
        f"Observations: {summary.total_observations}  |  "
        f"Non-compliances: {summary.total_non_compliances}  |  "
        f"Critical: {summary.critical_findings}"
    )
    if summary.compliance_score is not None:
        stats += f"  |  Compliance Score: {summary.compliance_score:.1f}%"
    pdf.cell(0, 6, stats, ln=True)
    pdf.ln(6)

    # -- Observations
    _section_heading(pdf, font_family, font_size, "2. Observations")
    if report.observations:
        for obs in report.observations:
            pdf.set_font(font_family, "B", font_size - 1)
            pdf.cell(0, 6, f"[{obs.observation_id}] {obs.category.title()}", ln=True)
            pdf.set_font(font_family, "", font_size)
            pdf.multi_cell(0, 5, obs.description)
            if obs.location:
                _label_value(pdf, font_family, font_size - 1, "Location", obs.location)
            if obs.evidence:
                _label_value(pdf, font_family, font_size - 1, "Evidence", obs.evidence)
            pdf.ln(3)
    else:
        pdf.set_font(font_family, "I", font_size)
        pdf.cell(0, 6, "No observations recorded.", ln=True)
    pdf.ln(4)

    # -- Non-compliances
    _section_heading(pdf, font_family, font_size, "3. Non-Compliance Findings")
    if report.non_compliances:
        for nc in report.non_compliances:
            severity_colour = _severity_colour(nc.severity.value)
            pdf.set_font(font_family, "B", font_size - 1)
            pdf.set_text_color(*severity_colour)
            pdf.cell(
                0, 6,
                f"[{nc.finding_id}] [{nc.severity.value.upper()}]",
                ln=True,
            )
            pdf.set_text_color(0, 0, 0)
            pdf.set_font(font_family, "", font_size)
            pdf.multi_cell(0, 5, nc.description)
            if nc.regulation_reference:
                _label_value(
                    pdf, font_family, font_size - 1,
                    "Regulation", nc.regulation_reference,
                )
            if nc.evidence:
                _label_value(pdf, font_family, font_size - 1, "Evidence", nc.evidence)
            if nc.required_action:
                _label_value(
                    pdf, font_family, font_size - 1,
                    "Required Action", nc.required_action,
                )
            pdf.ln(3)
    else:
        pdf.set_font(font_family, "I", font_size)
        pdf.cell(0, 6, "No non-compliance findings.", ln=True)
    pdf.ln(4)

    # -- Recommendations
    _section_heading(pdf, font_family, font_size, "4. Recommendations")
    if report.recommendations:
        for rec in report.recommendations:
            pdf.set_font(font_family, "B", font_size - 1)
            pdf.cell(
                0, 6,
                f"[{rec.recommendation_id}] Priority: {rec.priority.upper()}",
                ln=True,
            )
            pdf.set_font(font_family, "", font_size)
            pdf.multi_cell(0, 5, rec.description)
            if rec.timeline:
                _label_value(pdf, font_family, font_size - 1, "Timeline", rec.timeline)
            if rec.related_finding_id:
                _label_value(
                    pdf, font_family, font_size - 1,
                    "Related Finding", rec.related_finding_id,
                )
            pdf.ln(3)
    else:
        pdf.set_font(font_family, "I", font_size)
        pdf.cell(0, 6, "No recommendations.", ln=True)

    # -- Footer with confidence
    pdf.ln(8)
    pdf.set_font(font_family, "I", font_size - 2)
    pdf.set_text_color(120, 120, 120)
    if report.confidence_score is not None:
        pdf.cell(
            0, 5,
            f"Extraction confidence: {report.confidence_score:.1%}",
            ln=True,
        )
    pdf.cell(
        0, 5,
        "This report was generated automatically by VaidyaNetra Report Generator.",
        ln=True,
    )

    return pdf.output()


# -- Helpers ------------------------------------------------------------------


def _section_heading(
    pdf: Any, font_family: str, font_size: int, title: str
) -> None:
    """Render a section heading with an underline."""
    pdf.set_font(font_family, "B", font_size + 2)
    pdf.cell(0, 8, title, ln=True)
    pdf.set_draw_color(60, 60, 60)
    pdf.line(pdf.l_margin, pdf.get_y(), 210 - pdf.r_margin, pdf.get_y())
    pdf.ln(4)


def _label_value(
    pdf: Any, font_family: str, font_size: int, label: str, value: str
) -> None:
    """Render a bold label followed by a normal value."""
    pdf.set_font(font_family, "B", font_size)
    label_width = pdf.get_string_width(f"{label}: ") + 2
    pdf.cell(label_width, 5, f"{label}: ")
    pdf.set_font(font_family, "", font_size)
    pdf.multi_cell(0, 5, value)


def _severity_colour(severity: str) -> tuple[int, int, int]:
    """Return an RGB colour tuple for the given severity level."""
    return {
        "critical": (200, 0, 0),
        "major": (200, 100, 0),
        "minor": (180, 160, 0),
        "observation": (80, 80, 80),
    }.get(severity, (0, 0, 0))
