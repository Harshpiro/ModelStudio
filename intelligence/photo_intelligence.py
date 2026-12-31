"""Central intelligence facade for ModelStudio AI.

Unifies aesthetic scoring, technical quality separation, confidence labels,
similarity grouping, and outfit-agnostic preference memory.
"""
from __future__ import annotations

from typing import Any

from .aesthetic_scoring import PRIORITY_STYLES, rank_photos, score_for_sort
from .confidence_engine import normalize_confidence
from .preference_engine import build_prompt_preferences, get_preference_summary
from .similarity_engine import dhash_bits, group_similar_photos


def normalize_report(report: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw vision-model report with separated quality, confidence & scores."""
    overall = float(report.get("overall_score", 0) or 0)
    potential = float(report.get("potential_score", overall) or overall)
    tq = report.get("technical_quality")
    conf, unc = normalize_confidence(report)
    return {
        "overall": overall,
        "potential": potential,
        "technical_quality": float(tq) if tq is not None else None,
        "confidence": conf,
        "uncertainty_reason": unc,
        "scores": dict(report.get("scores") or {}),
        "why": str(report.get("why", "")),
        "strengths": list(report.get("strengths") or []),
        "improvement_areas": list(report.get("improvement_areas") or []),
        "crop_suggestions": list(report.get("crop_suggestions") or []),
        "recommended_styles": list(report.get("recommended_styles") or []),
        "rejection_reasons": list(report.get("rejection_reasons") or []),
    }


__all__ = [
    "PRIORITY_STYLES",
    "build_prompt_preferences",
    "dhash_bits",
    "get_preference_summary",
    "group_similar_photos",
    "normalize_confidence",
    "normalize_report",
    "rank_photos",
    "score_for_sort",
]
