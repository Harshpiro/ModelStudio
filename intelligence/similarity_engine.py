"""Multi-stage perceptual similarity & quality-first diversity engine.

Stage 1 (cheap, 0 API cost): dHash + 3x3 spatial luminance/color composition grid + aspect ratio.
Stage 2 (future Phase 4): local MobileCLIP / SigLIP embeddings + temporal proximity.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def dhash_bits(img: Image.Image) -> str:
    """64-bit horizontal difference hash as a bit string."""
    g = list(img.convert("L").resize((9, 8)).getdata())
    return "".join("1" if g[r * 9 + c] > g[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))


def hamming_distance(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def composition_signature(img: Image.Image) -> np.ndarray:
    """Compact 27-float spatial RGB composition signature (3x3 average color grid, 0..1)."""
    rgb = img.convert("RGB").resize((3, 3))
    return np.asarray(rgb, dtype=np.float32).reshape(-1) / 255.0


def photo_fingerprint(img: Image.Image) -> dict[str, Any]:
    """Multi-signal local fingerprint capturing structure, composition/mood, and framing."""
    w, h = img.size
    return {
        "dhash": dhash_bits(img),
        "comp": composition_signature(img),
        "aspect": float(w) / float(max(1, h)),
    }


def visual_similarity(fp_a: dict[str, Any], fp_b: dict[str, Any]) -> float:
    """Return similarity in [0.0, 1.0] blending structure (dHash), composition/color, and aspect."""
    ha, hb = str(fp_a.get("dhash", "")), str(fp_b.get("dhash", ""))
    hash_sim = (1.0 - (hamming_distance(ha, hb) / 64.0)) if (ha and hb and len(ha) == len(hb)) else 0.0

    ca, cb = fp_a.get("comp"), fp_b.get("comp")
    if ca is not None and cb is not None:
        # L2 distance across 27 normalized RGB values (max sqrt(27) ~= 5.196)
        dist = float(np.linalg.norm(np.asarray(ca, dtype=np.float32) - np.asarray(cb, dtype=np.float32)))
        comp_sim = max(0.0, 1.0 - (dist / 2.2))
    else:
        comp_sim = hash_sim

    aa, ab = float(fp_a.get("aspect", 1.0) or 1.0), float(fp_b.get("aspect", 1.0) or 1.0)
    aspect_diff = abs(aa - ab) / max(aa, ab, 1e-6)
    aspect_sim = max(0.0, 1.0 - aspect_diff)

    return max(0.0, min(1.0, 0.55 * hash_sim + 0.35 * comp_sim + 0.10 * aspect_sim))


def diversity_rank(
    photos: list[dict[str, Any]],
    score_key: str = "match",
    sim_threshold: float = 0.84,
    penalty_weight: float = 12.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Quality-first, diversity-aware greedy MMR-style ranking.

    - Never lets a mediocre photo beat a much stronger one.
    - Penalizes redundant shots that are visually and compositionally very similar
      to an already-selected higher-scoring photo.
    - Marks true near-duplicates (sim >= sim_threshold) as `duplicates` rather than
      dropping them blindly.
    Returns (selected_ordered, near_duplicates).
    """
    pool = sorted(photos, key=lambda x: -float(x.get(score_key, x.get("overall", 0)) or 0))
    selected: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    remaining = list(pool)

    while remaining:
        if not selected:
            chosen = remaining.pop(0)
            chosen["max_sim_to_selected"] = 0.0
            selected.append(chosen)
            continue

        best_idx = 0
        best_eff = -1e9
        best_sim = 0.0
        for i, cand in enumerate(remaining):
            base = float(cand.get(score_key, cand.get("overall", 0)) or 0)
            cfp = cand.get("fingerprint")
            max_sim = 0.0
            if isinstance(cfp, dict):
                for s in selected:
                    sfp = s.get("fingerprint")
                    if isinstance(sfp, dict):
                        max_sim = max(max_sim, visual_similarity(cfp, sfp))
            eff = base - (penalty_weight * max_sim if max_sim >= 0.65 else 0.0)
            if eff > best_eff:
                best_eff = eff
                best_idx = i
                best_sim = max_sim

        chosen = remaining.pop(best_idx)
        chosen["max_sim_to_selected"] = round(best_sim, 3)
        if best_sim >= sim_threshold:
            duplicates.append(chosen)
        else:
            selected.append(chosen)

    return selected, duplicates


def group_similar_photos(
    photos: list[dict[str, Any]],
    max_hamming: int = 10,
) -> list[dict[str, Any]]:
    """Group visually similar photos around the highest-scoring leader."""
    ordered = sorted(photos, key=lambda x: -float(x.get("overall", 0) or 0))
    groups: list[dict[str, Any]] = []
    for p in ordered:
        h = str(p.get("hash", ""))
        placed = False
        if h:
            for g in groups:
                lh = str(g["leader"].get("hash", ""))
                if lh and hamming_distance(h, lh) <= max_hamming:
                    g["members"].append(p)
                    placed = True
                    break
        if not placed:
            groups.append({"id": f"g_{p.get('id', len(groups))}", "leader": p, "members": [p]})
    return groups
