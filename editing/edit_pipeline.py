"""Phase 5 editing pipeline contract (user-approved edits only).

Flow: Selected Photo -> Improvement Report -> Edit Recommendation ->
      User Approval -> Editing Model -> Before/After -> Save New Variant.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .presets import apply_preset
from .variants import apply_crop_variant


def apply_local_variant(
    src_path: Path,
    preset: str = "Original",
    crop_variant: str = "Original (Full)",
) -> Image.Image:
    """Apply non-destructive local crop + preset without touching the original."""
    with Image.open(src_path) as im:
        out = im.convert("RGB")
        out = apply_crop_variant(out, crop_variant)
        out = apply_preset(out, preset)
        return out


def build_edit_recommendation(report: dict[str, Any]) -> dict[str, Any]:
    """Extract safe, user-reviewable edit suggestions from a photo report."""
    return {
        "improvement_areas": list(report.get("improvement_areas") or []),
        "crop_suggestions": list(report.get("crop_suggestions") or []),
        "identity_changes_allowed": False,
    }
