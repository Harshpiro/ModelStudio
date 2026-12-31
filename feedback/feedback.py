"""Intelligent local feedback loop for ModelStudio AI (in-context preference learning).

Stores rich per-photo feedback in `feedback/feedback.json` and distills it into
a compact, outfit-agnostic preference summary for future vision-model prompts.
Note: This is in-context preference learning, not model fine-tuning.
Preference learning is kept strictly separate from objective technical-quality scoring.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

FEEDBACK_PATH = Path(__file__).resolve().parent / "feedback.json"

QUICK_TAGS_GOOD = [
    "great_expression",
    "strong_posture",
    "confident_vibe",
    "good_facial_angle",
    "good_composition",
    "natural_look",
    "model_like",
    "good_lighting",
]
QUICK_TAGS_BAD = [
    "open_mouth",
    "awkward_hands",
    "blurry",
    "bad_posture",
    "unflattering_angle",
    "weak_expression",
    "poor_lighting",
    "bad_background",
    "unnatural_edit",
    "too_similar",
]

# Legacy generic placeholders that carry no actionable reason signal
_GENERIC_TAGS = {"good shot", "weak shot", "good_shot", "weak_shot"}


def _load_records(path: Path = FEEDBACK_PATH) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _save_records(records: list[dict], path: Path = FEEDBACK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def record_vote(
    photo_id: str,
    vote: str,
    tags: list[str] | None = None,
    preferred_styles: list[str] | None = None,
    feedback_type: str = "",
    custom_note: str = "",
    mismatched_style: str = "",
    path: Path = FEEDBACK_PATH,
) -> dict:
    """Save or update a rich feedback entry for `photo_id`."""
    vote_raw = str(vote).lower().strip()
    if vote_raw in ("good", "up", "like", "1"):
        vote_norm = "good"
    elif vote_raw in ("style_mismatch", "mismatch"):
        vote_norm = "style_mismatch"
    else:
        vote_norm = "bad"

    if not feedback_type:
        if vote_norm == "good":
            feedback_type = "positive"
        elif vote_norm == "style_mismatch":
            feedback_type = "style_mismatch"
        else:
            feedback_type = "photo_rejection"

    entry = {
        "photo_id": str(photo_id),
        "vote": vote_norm,
        "feedback_type": feedback_type,
        "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
        "preferred_styles": [str(s).strip().lower() for s in (preferred_styles or []) if str(s).strip()],
        "mismatched_style": str(mismatched_style or "").strip().lower(),
        "custom_note": str(custom_note or "").strip(),
        "timestamp": datetime.now().strftime("%Y-%m-%d"),
    }
    records = [r for r in _load_records(path) if r.get("photo_id") != entry["photo_id"]]
    records.append(entry)
    _save_records(records, path)
    return entry


def delete_vote(photo_id: str, path: Path = FEEDBACK_PATH) -> bool:
    """Undo/remove feedback for `photo_id`. Returns True if a record was removed."""
    records = _load_records(path)
    kept = [r for r in records if str(r.get("photo_id")) != str(photo_id)]
    if len(kept) == len(records):
        return False
    _save_records(kept, path)
    return True


def get_vote_map(path: Path = FEEDBACK_PATH) -> dict[str, dict]:
    """Return {photo_id: entry} for fast UI lookups."""
    return {str(r.get("photo_id")): r for r in _load_records(path) if r.get("photo_id")}


def build_summary(path: Path = FEEDBACK_PATH, max_items: int = 6) -> dict:
    """Build a compact local preference summary from saved feedback records."""
    records = _load_records(path)
    pos_tags: Counter[str] = Counter()
    neg_tags: Counter[str] = Counter()
    mismatches: Counter[str] = Counter()
    styles: Counter[str] = Counter()
    good_count = 0
    bad_count = 0
    mismatch_count = 0

    for r in records:
        vote = r.get("vote")
        ftype = r.get("feedback_type") or ""
        raw_tags = [str(t).strip() for t in (r.get("tags") or []) if str(t).strip()]
        clean_tags = [
            t.replace("_", " ") for t in raw_tags
            if t.lower() not in _GENERIC_TAGS and t.replace("_", " ").lower() not in _GENERIC_TAGS
        ]
        if vote == "good":
            good_count += 1
            pos_tags.update(clean_tags)
            for s in r.get("preferred_styles") or []:
                if str(s).strip():
                    styles[str(s).strip().lower()] += 1
        elif vote == "style_mismatch" or ftype == "style_mismatch":
            mismatch_count += 1
            ms = str(r.get("mismatched_style") or "").strip().lower()
            if ms:
                mismatches[ms] += 1
        else:
            bad_count += 1
            neg_tags.update(clean_tags)

    return {
        "total_votes": len(records),
        "good_count": good_count,
        "bad_count": bad_count,
        "mismatch_count": mismatch_count,
        "positive_patterns": [k for k, _ in pos_tags.most_common(max_items)],
        "negative_patterns": [k for k, _ in neg_tags.most_common(max_items)],
        "style_mismatches": [k for k, _ in mismatches.most_common(max_items)],
        "style_preferences": [k for k, _ in styles.most_common(max_items)],
    }


def format_prompt_hint(path: Path = FEEDBACK_PATH) -> str:
    """Compact outfit-agnostic preference block injected into prompts.

    Deliberately excludes style_preferences and style_mismatches so feedback
    never overfits to a previous video's outfit/vibe — only face, expression,
    posture & hand-quality cues are sent to the model.
    """
    summary = build_summary(path)
    parts: list[str] = []
    if summary["positive_patterns"]:
        parts.append("Liked: " + ", ".join(summary["positive_patterns"]))
    if summary["negative_patterns"]:
        parts.append("Avoid: " + ", ".join(summary["negative_patterns"]))
    if not parts:
        return ""
    return (
        "USER QUALITY PREFERENCES (outfit-agnostic — apply to face, expression, posture & hands ONLY, "
        "not clothing style, and keep technical_quality objective): " + " | ".join(parts) + ". "
    )
