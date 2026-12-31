"""Confidence & uncertainty normalization for vision-model evaluations."""
from __future__ import annotations

from typing import Any

VALID_CONFIDENCE = {"high", "medium", "low"}


def normalize_confidence(report: dict[str, Any]) -> tuple[str, str]:
    """Return (confidence_level, uncertainty_reason) with safe defaults."""
    raw = str(report.get("confidence", "")).strip().lower()
    level = raw if raw in VALID_CONFIDENCE else ""
    reason = str(report.get("uncertainty_reason", "")).strip()
    if level == "high":
        reason = ""
    return level, reason
