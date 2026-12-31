"""Head-safe crop variant definitions for ModelStudio AI."""
from __future__ import annotations

from PIL import Image

CROP_VARIANTS = [
    "Original (Full)",
    "4:5 Head-Safe Top",
    "4:5 Centered",
    "1:1 Portrait Square",
    "Upper-Body Tight",
]


def apply_crop_variant(img: Image.Image, variant: str) -> Image.Image:
    """Return a non-destructive cropped copy matching `variant`."""
    if not variant or variant == "Original (Full)":
        return img
    w, h = img.size
    if variant == "4:5 Head-Safe Top":
        cw, ch = min(w, int(h * 4 / 5)), min(h, int(w * 5 / 4))
        x = max(0, (w - cw) // 2)
        y = max(0, int((h - ch) * 0.08))
        return img.crop((x, y, x + cw, y + ch))
    if variant == "4:5 Centered":
        cw, ch = min(w, int(h * 4 / 5)), min(h, int(w * 5 / 4))
        x = max(0, (w - cw) // 2)
        y = max(0, (h - ch) // 2)
        return img.crop((x, y, x + cw, y + ch))
    if variant == "1:1 Portrait Square":
        s = min(w, h)
        x = max(0, (w - s) // 2)
        y = max(0, int((h - s) * 0.15))
        return img.crop((x, y, x + s, y + s))
    if variant == "Upper-Body Tight":
        cw, ch = int(w * 0.78), int(h * 0.78)
        x = max(0, (w - cw) // 2)
        y = max(0, int((h - ch) * 0.10))
        return img.crop((x, y, x + cw, y + ch))
    return img
