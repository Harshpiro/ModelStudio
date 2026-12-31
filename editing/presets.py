"""Local Pinterest-style color presets for Stage 2 editing (0 API cost).

Presets are subtle, natural, and never alter face or body shape.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PRESETS = [
    "Original",
    "Moody Editorial",
    "Warm Film",
    "Clean Natural",
    "B&W Grain",
]


def _add_grain(arr: np.ndarray, strength: float = 5.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, strength, arr.shape[:2])[:, :, None]
    return np.clip(arr + noise, 0, 255)


def apply_preset(img: Image.Image, preset: str) -> Image.Image:
    """Apply a named Pinterest editorial look to an RGB PIL image."""
    if not preset or preset == "Original":
        return img

    out = img.convert("RGB")

    if preset == "Moody Editorial":
        out = ImageEnhance.Brightness(out).enhance(0.93)
        out = ImageEnhance.Contrast(out).enhance(1.14)
        out = ImageEnhance.Color(out).enhance(0.84)
        arr = np.asarray(out, dtype=np.float32)
        # Cool shadows, subtle muted highlights
        arr[:, :, 0] *= 0.98
        arr[:, :, 1] *= 0.99
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.04 + 4.0, 0, 255)
        arr = _add_grain(arr, strength=2.5)
        return Image.fromarray(arr.astype(np.uint8), "RGB")

    if preset == "Warm Film":
        out = ImageEnhance.Contrast(out).enhance(1.06)
        out = ImageEnhance.Color(out).enhance(1.08)
        arr = np.asarray(out, dtype=np.float32)
        # Gentle film lift + warm golden midtones
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.05 + 6.0, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.02 + 2.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.93 + 6.0, 0, 255)
        arr = _add_grain(arr, strength=3.5)
        return Image.fromarray(arr.astype(np.uint8), "RGB")

    if preset == "Clean Natural":
        out = ImageEnhance.Brightness(out).enhance(1.03)
        out = ImageEnhance.Contrast(out).enhance(1.05)
        out = ImageEnhance.Color(out).enhance(1.04)
        return out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=3))

    if preset == "B&W Grain":
        gray = out.convert("L")
        gray = ImageEnhance.Contrast(gray).enhance(1.18)
        gray = ImageEnhance.Brightness(gray).enhance(0.98)
        arr = np.asarray(gray, dtype=np.float32)
        rng = np.random.default_rng(42)
        arr = np.clip(arr + rng.normal(0.0, 6.0, arr.shape), 0, 255)
        return Image.fromarray(arr.astype(np.uint8), "L").convert("RGB")

    return out
