"""Aesthetic vs technical quality separation and independent style ranking."""
from __future__ import annotations

from typing import Any

PRIORITY_STYLES = [
    "Confident",
    "Masculine",
    "Model-like",
    "Cute",
    "Gentleman",
    "Editorial",
    "Natural",
    "Cinematic",
]


def score_for_sort(photo: dict[str, Any], sort_by: str = "Overall") -> float:
    """Return the independent ranking key without conflating technical and aesthetic scores."""
    rep = photo.get("report") if isinstance(photo.get("report"), dict) else photo
    overall = float(photo.get("overall", rep.get("overall_score", 0)) or 0)
    scores = photo.get("scores") or rep.get("scores") or {}
    if sort_by == "Technical quality":
        tq = photo.get("technical_quality", rep.get("technical_quality"))
        return float(tq) if tq is not None else overall
    if sort_by == "Aesthetic appeal":
        aa = photo.get("aesthetic_appeal", rep.get("aesthetic_appeal", scores.get("Aesthetic")))
        return float(aa) if aa is not None else overall
    if sort_by == "Potential":
        return float(photo.get("potential", rep.get("potential_score", overall)) or overall)
    if sort_by == "Expression":
        ex = photo.get("expression_score", rep.get("expression_score", scores.get("Expression")))
        return float(ex) if ex is not None else overall
    if sort_by == "Posture":
        ps = photo.get("posture_score", rep.get("posture_score"))
        return float(ps) if ps is not None else overall
    if sort_by == "Composition":
        co = photo.get("composition_score", rep.get("composition_score", scores.get("Composition")))
        return float(co) if co is not None else overall
    if sort_by == "Overall":
        return overall
    return float(scores.get(sort_by, 0) or 0)


def rank_photos(
    photos: list[dict[str, Any]],
    sort_by: str = "Overall",
    threshold: float = 70.0,
) -> list[dict[str, Any]]:
    """Filter by objective threshold and sort independently by `sort_by`."""
    passing = [
        p for p in photos
        if float(p.get("overall", (p.get("report") or {}).get("overall_score", 0)) or 0) >= threshold
        and not (p.get("rejection_reasons") or (p.get("report") or {}).get("rejection_reasons"))
    ]
    return sorted(passing, key=lambda p: -score_for_sort(p, sort_by))
