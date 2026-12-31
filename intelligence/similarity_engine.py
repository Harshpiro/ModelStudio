"""Multi-stage perceptual similarity & grouping engine.

Stage 1 (cheap): dHash / pHash distance.
Stage 2 (future Phase 4): local MobileCLIP / SigLIP embeddings + temporal proximity.
"""
from __future__ import annotations

from typing import Any

from PIL import Image


def dhash_bits(img: Image.Image) -> str:
    """64-bit horizontal difference hash as a bit string."""
    g = list(img.convert("L").resize((9, 8)).getdata())
    return "".join("1" if g[r * 9 + c] > g[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))


def hamming_distance(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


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
