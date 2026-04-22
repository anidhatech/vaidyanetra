"""
Report generation API endpoints.

Provides endpoints for generating structured regulatory reports
from unstructured inspection notes, with JSON and PDF output.

All endpoints are prefixed with ``/api/v1/report`` and require
a valid JWT bearer token.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import Response

from vaidyanetra.common.auth import get_current_user, require_permission, Permission
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.storage import MinIOStorage, get_storage
from vaidyanetra.services.report_generator.config import (
    ReportGeneratorSettings,
    get_report_generator_settings,
)
from vaidyanetra.services.report_generator.schemas import (
    GenerateReportRequest,
    GenerateReportResponse,
    Observation,
    NonCompliance,
    Recommendation,
    ReportFormat,
    ReportSummary,
    StructuredReport,
)
from vaidyanetra.services.report_generator.services.report_engine import (
    ReportGenConfig,
    generate_report,
)
from vaidyanetra.services.report_generator.services.pdf_generator import (
    generate_pdf,
)
from vaidyanetra.services.report_generator.services.template_renderer import (
    apply_template_defaults,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/report",
    tags=["report"],
)


# -- Dependency shortcuts ----------------------------------------------------


async def _get_settings() -> ReportGeneratorSettings:
    """FastAPI dependency returning report generator settings."""
    return get_report_generator_settings()


async def _get_minio_storage() -> MinIOStorage:
    """FastAPI dependency returning the MinIO storage singleton."""
    return get_storage()


# -- POST /api/v1/report/generate -------------------------------------------


@router.post(
    "/generate",
    response_model=GenerateReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate structured regulatory report",
    description=(
        "Accept unstructured inspection notes and generate a structured "
        "regulatory report with Summary, Observations, Non-compliance "
        "findings, and Recommendations. Supports JSON and PDF output."
    ),
)
async def generate_report_endpoint(
    body: GenerateReportRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.REPORTS_GENERATE)),
    settings: ReportGeneratorSettings = Depends(_get_settings),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> GenerateReportResponse:
    """
    Generate a structured regulatory report from inspection notes.

    Uses LLaMA 3 (primary) or Flan-T5 (fallback) to extract and
    structure the report content.

    Args:
        body: Validated request body with inspection notes.
        request: Starlette request (for request-ID).
        current_user: Authenticated user from JWT middleware.
        settings: Report generator configuration.
        storage: MinIO storage for PDF uploads.

    Returns:
        A :class:`GenerateReportResponse` with the structured report
        and optional PDF URL.
    """
    request_id = getattr(request.state, "request_id", None)

    logger.info(
        "report_generation_request",
        request_id=request_id,
        notes_length=len(body.inspection_notes),
        output_format=body.output_format.value,
        facility=body.facility_name,
    )

    config = ReportGenConfig(
        max_new_tokens=settings.REPORT_LLAMA_MAX_NEW_TOKENS,
        temperature=settings.REPORT_LLAMA_TEMPERATURE,
        use_llama=settings.REPORT_LLAMA_ENABLED,
        flan_max_new_tokens=settings.REPORT_FLAN_T5_MAX_NEW_TOKENS,
    )

    try:
        report_data = generate_report(
            notes=body.inspection_notes,
            config=config,
            facility_name=body.facility_name,
            inspection_date=body.inspection_date,
            inspector_name=body.inspector_name,
        )
    except RuntimeError as exc:
        logger.error("report_generation_failed", request_id=request_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    # Apply template defaults
    report_data = apply_template_defaults(
        report_data,
        facility_name=body.facility_name,
        inspection_date=body.inspection_date,
        inspector_name=body.inspector_name,
    )

    # Build the structured report model
    structured_report = StructuredReport(
        report_id=report_data["report_id"],
        summary=ReportSummary(**report_data["summary"]),
        observations=[Observation(**o) for o in report_data["observations"]],
        non_compliances=[NonCompliance(**nc) for nc in report_data["non_compliances"]],
        recommendations=[Recommendation(**r) for r in report_data["recommendations"]],
        raw_notes=body.inspection_notes if body.include_raw_notes else None,
        model_used=report_data.get("model_used"),
        confidence_score=report_data.get("confidence_score"),
        processing_time_ms=report_data.get("processing_time_ms"),
    )

    # Generate PDF if requested
    pdf_url: str | None = None
    if body.output_format in (ReportFormat.PDF, ReportFormat.BOTH):
        try:
            pdf_bytes = generate_pdf(
                structured_report,
                font_family=settings.REPORT_PDF_FONT_FAMILY,
                font_size=settings.REPORT_PDF_FONT_SIZE,
                margin_mm=settings.REPORT_PDF_MARGIN_MM,
            )
            # Upload to MinIO
            object_name = (
                f"{settings.REPORT_MINIO_PREFIX}/"
                f"{structured_report.report_id}.pdf"
            )
            storage.put_object(
                bucket_name=settings.MINIO_BUCKET_NAME,
                object_name=object_name,
                data=pdf_bytes,
                content_type="application/pdf",
            )
            pdf_url = f"{settings.MINIO_BUCKET_NAME}/{object_name}"
            logger.info(
                "report_pdf_uploaded",
                request_id=request_id,
                object_name=object_name,
            )
        except Exception as exc:
            logger.warning(
                "pdf_generation_failed",
                request_id=request_id,
                error=str(exc),
            )

    logger.info(
        "report_generation_complete",
        request_id=request_id,
        report_id=structured_report.report_id,
        observations=len(structured_report.observations),
        non_compliances=len(structured_report.non_compliances),
        recommendations=len(structured_report.recommendations),
        confidence=structured_report.confidence_score,
        processing_time_ms=structured_report.processing_time_ms,
    )

    return GenerateReportResponse(
        report=structured_report,
        pdf_url=pdf_url,
        request_id=request_id,
    )


# -- GET /api/v1/report/{report_id}/pdf -------------------------------------


@router.get(
    "/{report_id}/pdf",
    summary="Download report as PDF",
    description="Retrieve a previously generated report as a PDF file.",
    responses={
        200: {"content": {"application/pdf": {}}, "description": "PDF file"},
        404: {"description": "Report not found"},
    },
)
async def download_report_pdf(
    report_id: str,
    current_user=Depends(require_permission(Permission.REPORTS_READ)),
    settings: ReportGeneratorSettings = Depends(_get_settings),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> Response:
    """
    Download a previously generated report PDF from MinIO.

    Args:
        report_id: Report identifier.
        current_user: Authenticated user.
        settings: Report generator configuration.
        storage: MinIO storage.

    Returns:
        PDF file as a binary response.

    Raises:
        HTTPException 404: If the PDF is not found.
    """
    object_name = f"{settings.REPORT_MINIO_PREFIX}/{report_id}.pdf"

    try:
        pdf_data = storage.get_object(
            bucket_name=settings.MINIO_BUCKET_NAME,
            object_name=object_name,
        )
        return Response(
            content=pdf_data,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{report_id}.pdf"'
            },
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF not found for report '{report_id}'.",
        )
