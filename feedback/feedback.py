"""Local feedback loop for ModelStudio AI (in-context preference learning).

Stores user votes in `output/feedback.json` and distills them into a compact
preference summary that is injected into future vision-model prompts.
Note: This is in-context preference learning, not model fine-tuning.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

FEEDBACK_PATH = Path(__file__).resolve().parent / "feedback.json"

QUICK_TAGS_GOOD = [
    "natural_expression",
    "strong_posture",
    "clean_composition",
    "good_lighting",
    "great_outfit",
    "confident",
]
QUICK_TAGS_BAD = [
    "open_mouth",
    "awkward_hands",
    "blurry",
    "closed_eyes",
    "too_similar",
    "bad_framing",
]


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
    path: Path = FEEDBACK_PATH,
) -> dict:
    """Save or update a user vote for `photo_id`."""
    vote_norm = "good" if str(vote).lower() in ("good", "up", "like", "1") else "bad"
    entry = {
        "photo_id": str(photo_id),
        "vote": vote_norm,
        "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
        "preferred_styles": [str(s).strip().lower() for s in (preferred_styles or []) if str(s).strip()],
        "timestamp": datetime.now().strftime("%Y-%m-%d"),
    }
    records = [r for r in _load_records(path) if r.get("photo_id") != entry["photo_id"]]
    records.append(entry)
    _save_records(records, path)
    return entry


def get_vote_map(path: Path = FEEDBACK_PATH) -> dict[str, dict]:
    """Return {photo_id: entry} for fast UI lookups."""
    return {str(r.get("photo_id")): r for r in _load_records(path) if r.get("photo_id")}


def build_summary(path: Path = FEEDBACK_PATH, max_items: int = 5) -> dict:
    """Build a compact local preference summary from saved votes."""
    records = _load_records(path)
    pos_tags: Counter[str] = Counter()
    neg_tags: Counter[str] = Counter()
    styles: Counter[str] = Counter()

    for r in records:
        vote = r.get("vote")
        tags = [str(t).replace("_", " ").strip() for t in (r.get("tags") or []) if str(t).strip()]
        if vote == "good":
            pos_tags.update(tags)
            for s in r.get("preferred_styles") or []:
                if str(s).strip():
                    styles[str(s).strip().lower()] += 1
        elif vote == "bad":
            neg_tags.update(tags)

    return {
        "positive_patterns": [k for k, _ in pos_tags.most_common(max_items)],
        "negative_patterns": [k for k, _ in neg_tags.most_common(max_items)],
        "style_preferences": [k for k, _ in styles.most_common(max_items)],
    }


def format_prompt_hint(path: Path = FEEDBACK_PATH) -> str:
    """Compact outfit-agnostic preference block injected into prompts.

    Deliberately excludes style_preferences so feedback never overfits to a
    previous video's outfit/vibe — only expression, posture, hands & quality cues.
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
        "not clothing style): " + " | ".join(parts) + ". "
    )
