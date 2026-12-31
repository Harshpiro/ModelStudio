"""Personal aesthetic memory & outfit-agnostic prompt hint builder."""
from __future__ import annotations

from feedback import build_summary, format_prompt_hint


def build_prompt_preferences() -> str:
    """Return compact outfit-agnostic preference text for AI prompts."""
    return format_prompt_hint()


def get_preference_summary() -> dict:
    """Return distilled positive/negative patterns from local feedback."""
    return build_summary()
