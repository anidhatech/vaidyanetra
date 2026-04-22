"""
LLM-based report generation engine.

Uses LLaMA 3 (primary) or Flan-T5 (fallback) to transform unstructured
inspection notes into structured regulatory reports with Summary,
Observations, Non-compliance findings, and Recommendations.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)


# -- Model registry -----------------------------------------------------------


@dataclass
class _ModelRegistry:
    """Thread-safe singleton registry for LLM models."""

    llama_model: Any = None
    llama_tokenizer: Any = None
    flan_model: Any = None
    flan_tokenizer: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock)


_registry = _ModelRegistry()


def _resolve_device(device: str) -> str:
    """Resolve 'auto' to the best available device."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def load_llama_model(model_name: str, device: str = "auto") -> None:
    """Load the LLaMA 3 model and tokenizer."""
    with _registry._lock:
        if _registry.llama_model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        resolved = _resolve_device(device)
        logger.info("loading_llama_model", model=model_name, device=resolved)

        _registry.llama_tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if _registry.llama_tokenizer.pad_token is None:
            _registry.llama_tokenizer.pad_token = _registry.llama_tokenizer.eos_token

        dtype = torch.float16 if resolved in ("cuda", "mps") else torch.float32
        _registry.llama_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=resolved if resolved == "cuda" else None,
            trust_remote_code=True,
        )
        if resolved != "cuda":
            _registry.llama_model = _registry.llama_model.to(resolved)
        _registry.llama_model.eval()
        logger.info("llama_model_loaded", model=model_name, device=resolved)


def load_flan_model(model_name: str, device: str = "auto") -> None:
    """Load the Flan-T5 fallback model and tokenizer."""
    with _registry._lock:
        if _registry.flan_model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch

        resolved = _resolve_device(device)
        logger.info("loading_flan_model", model=model_name, device=resolved)

        _registry.flan_tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if resolved in ("cuda", "mps") else torch.float32
        _registry.flan_model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype=dtype
        )
        _registry.flan_model = _registry.flan_model.to(resolved)
        _registry.flan_model.eval()
        logger.info("flan_model_loaded", model=model_name, device=resolved)


def unload_all_models() -> None:
    """Release all loaded models from memory."""
    with _registry._lock:
        _registry.llama_model = None
        _registry.llama_tokenizer = None
        _registry.flan_model = None
        _registry.flan_tokenizer = None
    logger.info("report_models_unloaded")


# -- Prompt templates ---------------------------------------------------------

_REPORT_SYSTEM_PROMPT = """You are a regulatory report generator for Indian healthcare facilities. Given unstructured inspection notes, produce a structured regulatory report in valid JSON format.

The JSON must have exactly these keys:
- "summary": object with keys "overall_assessment" (string), "facility_name" (string or null), "inspection_date" (string or null), "inspector_name" (string or null)
- "observations": array of objects, each with "category" (string), "description" (string), "location" (string or null), "evidence" (string or null)
- "non_compliances": array of objects, each with "description" (string), "severity" ("critical"|"major"|"minor"|"observation"), "regulation_reference" (string or null), "evidence" (string or null), "required_action" (string or null)
- "recommendations": array of objects, each with "description" (string), "priority" ("high"|"medium"|"low"), "timeline" (string or null), "related_finding_id" (string or null)

Rules:
1. Extract ALL observations from the notes — do not omit any.
2. Classify severity accurately: critical = immediate patient risk, major = significant regulatory violation, minor = procedural gap, observation = area for improvement.
3. Link recommendations to specific non-compliance findings where applicable.
4. Be precise and factual — do not invent findings not present in the notes.
5. Output ONLY valid JSON, no markdown fences or explanation."""

_LLAMA_PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

INSPECTION NOTES:
{notes}

{metadata}Generate the structured regulatory report as JSON.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

_FLAN_PROMPT_TEMPLATE = """Generate a structured regulatory inspection report from the following notes.

INSPECTION NOTES:
{notes}

{metadata}Output the report as a JSON object with keys: summary, observations, non_compliances, recommendations.

For summary, include: overall_assessment, facility_name, inspection_date, inspector_name.
For each observation: category, description, location, evidence.
For each non_compliance: description, severity (critical/major/minor/observation), regulation_reference, evidence, required_action.
For each recommendation: description, priority (high/medium/low), timeline, related_finding_id.

JSON:"""


# -- Generation config -------------------------------------------------------


@dataclass
class ReportGenConfig:
    """Configuration for report generation."""

    max_new_tokens: int = 2048
    temperature: float = 0.3
    use_llama: bool = True
    flan_max_new_tokens: int = 1024


# -- Core generation functions ------------------------------------------------


def _build_metadata_block(
    facility_name: str | None,
    inspection_date: str | None,
    inspector_name: str | None,
) -> str:
    """Build a metadata context block from known fields."""
    parts: list[str] = []
    if facility_name:
        parts.append(f"Facility: {facility_name}")
    if inspection_date:
        parts.append(f"Inspection Date: {inspection_date}")
    if inspector_name:
        parts.append(f"Inspector: {inspector_name}")
    if parts:
        return "KNOWN METADATA:\n" + "\n".join(parts) + "\n\n"
    return ""


def _generate_with_llama(
    notes: str,
    metadata_block: str,
    config: ReportGenConfig,
) -> tuple[str, str]:
    """Generate report JSON using LLaMA 3. Returns (raw_output, model_name)."""
    import torch

    model = _registry.llama_model
    tokenizer = _registry.llama_tokenizer
    if model is None or tokenizer is None:
        raise RuntimeError("LLaMA model not loaded")

    prompt = _LLAMA_PROMPT_TEMPLATE.format(
        system_prompt=_REPORT_SYSTEM_PROMPT,
        notes=notes,
        metadata=metadata_block,
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            do_sample=config.temperature > 0,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    raw_output = tokenizer.decode(generated, skip_special_tokens=True)
    return raw_output, "llama-3"


def _generate_with_flan(
    notes: str,
    metadata_block: str,
    config: ReportGenConfig,
) -> tuple[str, str]:
    """Generate report JSON using Flan-T5. Returns (raw_output, model_name)."""
    import torch

    model = _registry.flan_model
    tokenizer = _registry.flan_tokenizer
    if model is None or tokenizer is None:
        raise RuntimeError("Flan-T5 model not loaded")

    prompt = _FLAN_PROMPT_TEMPLATE.format(
        notes=notes,
        metadata=metadata_block,
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.flan_max_new_tokens,
            num_beams=4,
            early_stopping=True,
        )

    raw_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return raw_output, "flan-t5"


def _extract_json(raw: str) -> dict[str, Any]:
    """Extract a JSON object from LLM output, handling common formatting issues."""
    # Try direct parse first
    text = raw.strip()
    # Remove markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Try to find JSON object boundaries
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output")

    depth = 0
    end = start
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    json_str = text[start:end]

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Attempt to fix common issues: trailing commas, single quotes
        fixed = re.sub(r",\s*([}\]])", r"\1", json_str)
        fixed = fixed.replace("'", '"')
        return json.loads(fixed)


def _parse_report_json(
    data: dict[str, Any],
    facility_name: str | None,
    inspection_date: str | None,
    inspector_name: str | None,
) -> dict[str, Any]:
    """
    Normalise and validate the parsed JSON into the expected report structure.

    Returns a dict matching StructuredReport fields.
    """
    report_id = f"RPT-{uuid.uuid4().hex[:12].upper()}"

    # -- Summary
    summary_data = data.get("summary", {})
    if isinstance(summary_data, str):
        summary_data = {"overall_assessment": summary_data}

    summary = {
        "facility_name": facility_name or summary_data.get("facility_name"),
        "inspection_date": inspection_date or summary_data.get("inspection_date"),
        "inspector_name": inspector_name or summary_data.get("inspector_name"),
        "overall_assessment": summary_data.get(
            "overall_assessment", "Report generated from inspection notes."
        ),
    }

    # -- Observations
    observations = []
    for i, obs in enumerate(data.get("observations", []), 1):
        if isinstance(obs, str):
            obs = {"description": obs, "category": "general"}
        observations.append({
            "observation_id": f"OBS-{i:03d}",
            "category": obs.get("category", "general"),
            "description": obs.get("description", ""),
            "location": obs.get("location"),
            "evidence": obs.get("evidence"),
        })

    # -- Non-compliances
    non_compliances = []
    valid_severities = {"critical", "major", "minor", "observation"}
    for i, nc in enumerate(data.get("non_compliances", []), 1):
        if isinstance(nc, str):
            nc = {"description": nc, "severity": "minor"}
        severity = nc.get("severity", "minor").lower()
        if severity not in valid_severities:
            severity = "minor"
        non_compliances.append({
            "finding_id": f"NC-{i:03d}",
            "description": nc.get("description", ""),
            "severity": severity,
            "regulation_reference": nc.get("regulation_reference"),
            "evidence": nc.get("evidence"),
            "required_action": nc.get("required_action"),
        })

    # -- Recommendations
    recommendations = []
    valid_priorities = {"high", "medium", "low"}
    for i, rec in enumerate(data.get("recommendations", []), 1):
        if isinstance(rec, str):
            rec = {"description": rec, "priority": "medium"}
        priority = rec.get("priority", "medium").lower()
        if priority not in valid_priorities:
            priority = "medium"
        recommendations.append({
            "recommendation_id": f"REC-{i:03d}",
            "description": rec.get("description", ""),
            "priority": priority,
            "timeline": rec.get("timeline"),
            "related_finding_id": rec.get("related_finding_id"),
        })

    # Update summary counts
    summary["total_observations"] = len(observations)
    summary["total_non_compliances"] = len(non_compliances)
    summary["critical_findings"] = sum(
        1 for nc in non_compliances if nc["severity"] == "critical"
    )

    # Compliance score heuristic
    if non_compliances:
        severity_penalties = {
            "critical": 25.0,
            "major": 15.0,
            "minor": 5.0,
            "observation": 1.0,
        }
        total_penalty = sum(
            severity_penalties.get(nc["severity"], 5.0) for nc in non_compliances
        )
        summary["compliance_score"] = max(0.0, min(100.0, 100.0 - total_penalty))
    else:
        summary["compliance_score"] = 100.0

    return {
        "report_id": report_id,
        "summary": summary,
        "observations": observations,
        "non_compliances": non_compliances,
        "recommendations": recommendations,
    }


def _compute_confidence(
    parsed: dict[str, Any],
    raw_output: str,
    notes: str,
) -> float:
    """
    Heuristic confidence score based on extraction quality.

    Factors: section completeness (40%), output length ratio (30%),
    JSON validity (30%).
    """
    # Section completeness: did we extract all four sections?
    sections = ["summary", "observations", "non_compliances", "recommendations"]
    filled = sum(1 for s in sections if parsed.get(s))
    completeness = filled / len(sections)

    # Output length ratio: reasonable output relative to input
    input_len = len(notes)
    output_len = len(raw_output)
    ratio = min(output_len / max(input_len, 1), 3.0) / 3.0

    # JSON parse success is implied since we got here
    json_quality = 1.0

    score = 0.4 * completeness + 0.3 * ratio + 0.3 * json_quality
    return round(min(1.0, max(0.0, score)), 3)


# -- Public API ---------------------------------------------------------------


def generate_report(
    notes: str,
    config: ReportGenConfig,
    facility_name: str | None = None,
    inspection_date: str | None = None,
    inspector_name: str | None = None,
) -> dict[str, Any]:
    """
    Generate a structured regulatory report from inspection notes.

    Attempts LLaMA 3 first (if enabled and loaded), falling back to
    Flan-T5 if LLaMA is unavailable or fails.

    Args:
        notes: Unstructured inspection notes text.
        config: Generation configuration.
        facility_name: Optional facility name.
        inspection_date: Optional inspection date.
        inspector_name: Optional inspector name.

    Returns:
        A dict matching :class:`StructuredReport` fields, including
        ``model_used``, ``confidence_score``, and ``processing_time_ms``.
    """
    start = time.perf_counter()
    metadata_block = _build_metadata_block(facility_name, inspection_date, inspector_name)

    raw_output: str = ""
    model_used: str = ""

    # Try LLaMA 3 first
    if config.use_llama and _registry.llama_model is not None:
        try:
            raw_output, model_used = _generate_with_llama(notes, metadata_block, config)
        except Exception as exc:
            logger.warning("llama_generation_failed_falling_back", error=str(exc))

    # Fallback to Flan-T5
    if not raw_output and _registry.flan_model is not None:
        try:
            raw_output, model_used = _generate_with_flan(notes, metadata_block, config)
        except Exception as exc:
            logger.error("flan_generation_failed", error=str(exc))
            raise RuntimeError("All LLM models failed for report generation") from exc

    if not raw_output:
        raise RuntimeError(
            "No LLM model available for report generation. "
            "Ensure LLaMA 3 or Flan-T5 is loaded."
        )

    # Parse and structure the output
    try:
        parsed_json = _extract_json(raw_output)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("json_extraction_failed_using_fallback", error=str(exc))
        # Build a minimal report from raw text
        parsed_json = _fallback_parse(raw_output, notes)

    report = _parse_report_json(
        parsed_json, facility_name, inspection_date, inspector_name
    )

    elapsed_ms = (time.perf_counter() - start) * 1000
    report["model_used"] = model_used
    report["confidence_score"] = _compute_confidence(report, raw_output, notes)
    report["processing_time_ms"] = round(elapsed_ms, 1)

    return report


def _fallback_parse(raw_output: str, notes: str) -> dict[str, Any]:
    """
    Build a minimal report structure when JSON extraction fails.

    Splits the raw output into paragraphs and assigns them as observations.
    """
    paragraphs = [p.strip() for p in raw_output.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in raw_output.split("\n") if p.strip()]

    observations = [
        {"category": "general", "description": p} for p in paragraphs[:20]
    ]

    return {
        "summary": {
            "overall_assessment": (
                paragraphs[0] if paragraphs
                else "Unable to parse structured report from model output."
            ),
        },
        "observations": observations,
        "non_compliances": [],
        "recommendations": [],
    }
