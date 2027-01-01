"""Background worker for ModelStudio AI projects.

Runs multi-video + multi-photo extraction and scoring in a daemon thread so the
Streamlit UI stays responsive. Users can switch between saved projects, adjust
filters, or refresh the browser without stopping an active background job.

All live progress is written to:
  output/<run_name>/_internal/status.json
"""
from __future__ import annotations

import io
import json
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

import ai_pick
from intelligence import build_prompt_preferences
from intelligence.similarity_engine import (
    dhash_bits,
    diversity_rank,
    hamming_distance,
    photo_fingerprint,
)

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

STYLES = [
    "Confident", "Masculine", "Model-like", "Cute", "Gentleman", "Editorial", "Casual",
    "Mysterious", "Athletic", "Old money", "Cinematic", "Natural", "Charming", "Romantic",
]
EXTRA = ["Aesthetic", "Attractiveness presentation", "Instagram readiness", "Expression", "Composition"]

_LOCK = threading.Lock()
_ACTIVE_THREADS: dict[str, threading.Thread] = {}
_STOP_EVENTS: dict[str, threading.Event] = {}


def is_stop_requested(run_dir: Path) -> bool:
    """Return True if a pause has been requested for this run."""
    key = str(run_dir.resolve())
    with _LOCK:
        ev = _STOP_EVENTS.get(key)
        return bool(ev is not None and ev.is_set())


def wait_for_stop(run_dir: Path, timeout: float = 3.0) -> bool:
    """Wait briefly for a pausing worker thread to exit. Returns True if stopped."""
    key = str(run_dir.resolve())
    with _LOCK:
        ev = _STOP_EVENTS.get(key)
        t = _ACTIVE_THREADS.get(key)
    if ev is not None:
        ev.set()
    if t is not None and t.is_alive():
        t.join(timeout=max(0.1, timeout))
    return not (t is not None and t.is_alive())


def pause_project(run_dir: Path) -> bool:
    """Signal a running background project to pause cleanly at the current step."""
    key = str(run_dir.resolve())
    with _LOCK:
        ev = _STOP_EVENTS.get(key)
        t = _ACTIVE_THREADS.get(key)
        if ev is not None:
            ev.set()
        active = bool(t and t.is_alive())
    cur = read_status(run_dir)
    write_status(
        run_dir,
        "paused",
        cur.get("progress", 0.0),
        "Paused by user" if not active else "Pausing — waiting for current step to finish...",
        "Completed chunks are saved. You can switch models, delete, or click Resume.",
    )
    return active


def internal_dir_of(run_dir: Path) -> Path:
    return run_dir / "_internal"


_LOG_LOCK = threading.Lock()
_LAST_LOG_MSG: dict[str, str] = {}


def status_path_of(run_dir: Path) -> Path:
    return internal_dir_of(run_dir) / "status.json"


def activity_log_path_of(run_dir: Path) -> Path:
    return internal_dir_of(run_dir) / "activity.log"


def read_activity_log(run_dir: Path, limit: int = 200) -> list[str]:
    p = activity_log_path_of(run_dir)
    if not p.exists():
        return []
    try:
        lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        return lines[-max(1, limit):]
    except Exception:  # noqa: BLE001
        return []


def append_activity_log(run_dir: Path, state: str, headline: str, detail: str = "", error: str = "") -> None:
    msg_core = f"[{state.upper()}] {headline}"
    if detail:
        msg_core += f" | {detail}"
    if error:
        msg_core += f" | ERROR: {error}"
    # Collapse per-second rate-limit countdown ticks into one log entry
    dedup_key = re.sub(r"—\s*\d+s\s+left", "— waiting", msg_core)
    key = str(run_dir.resolve())
    with _LOG_LOCK:
        if _LAST_LOG_MSG.get(key) == dedup_key:
            return
        _LAST_LOG_MSG[key] = dedup_key
        p = activity_log_path_of(run_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%H:%M:%S")
        with p.open("a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] {msg_core}\n")


def read_status(run_dir: Path) -> dict:
    p = status_path_of(run_dir)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:  # noqa: BLE001
            pass
    return {}


def write_status(
    run_dir: Path,
    state: str,
    progress: float,
    headline: str,
    detail: str = "",
    error: str = "",
) -> None:
    p = status_path_of(run_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "state": state,
                "progress": round(min(max(float(progress), 0.0), 1.0), 4),
                "headline": headline,
                "detail": detail,
                "error": error,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    append_activity_log(run_dir, state, headline, detail=detail, error=error)


def is_running(run_dir: Path) -> bool:
    key = str(run_dir.resolve())
    with _LOCK:
        t = _ACTIVE_THREADS.get(key)
        return bool(t and t.is_alive())


def photo_cache_key(filename: str) -> str:
    """Stable key unaffected by rank prefixes (e.g. '01_frame330.jpg' -> 'frame330')."""
    stem = Path(filename).stem
    if "__" in stem:
        return stem
    m = re.search(r"(frame\d+)$", stem)
    return m.group(1) if m else stem


def _load_image(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _to_jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _instagram_crop(img: Image.Image, center: list[float] | tuple[float, float]) -> Image.Image:
    w, h = img.size
    cw, ch = min(w, h * 4 // 5), min(h, w * 5 // 4)
    cx = float(center[0]) if len(center) >= 1 else 0.5
    cy = float(center[1]) if len(center) >= 2 else 0.3
    x = int(min(max(cx * w - cw / 2, 0), w - cw))
    y = int(min(max(cy * h - ch * 0.3, 0), h - ch))
    out = img.crop((x, y, x + cw, y + ch)).resize((1080, 1350), Image.LANCZOS)
    return ImageEnhance.Color(ImageEnhance.Contrast(out).enhance(1.05)).enhance(1.03)


def _dhash(img: Image.Image) -> list[bool]:
    g = list(img.convert("L").resize((17, 16)).getdata())
    return [g[r * 17 + c] > g[r * 17 + c + 1] for r in range(16) for c in range(16)]


def _load_analysis_cache(run_dir: Path, custom: str) -> dict[str, dict]:
    p = internal_dir_of(run_dir) / "analysis_cache.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("custom", "") == custom and isinstance(data.get("reports"), dict):
            return data["reports"]
    except Exception:  # noqa: BLE001
        pass
    return {}


def _save_analysis_cache(run_dir: Path, custom: str, reports: dict[str, dict]) -> None:
    p = internal_dir_of(run_dir) / "analysis_cache.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"custom": custom, "reports": reports}, indent=2), encoding="utf-8")


def _analyse_photo(client, img: Image.Image, custom: str, limiter: ai_pick.RateLimiter, on_wait) -> dict:
    small = img.copy()
    small.thumbnail((1568, 1568))
    names = STYLES + EXTRA + (["Custom"] if custom else [])
    prompt = (
        "You are an AI aesthetic photo curator selecting Pinterest-worthy, Instagram-worthy, effortlessly cool "
        "fashion/lifestyle frames — NOT a technical sharpness detector or headshot evaluator. "
        "Do NOT rank a photo higher merely because it is brighter, sharper, centered, front-facing, or has a clean background. "
        "A slightly underexposed, grainy, or moody/cinematic photo or candid side-profile with great atmosphere, "
        "personality, and style can be FAR stronger than a sharp, well-lit, boring shot. "
        + build_prompt_preferences()
        + "CALIBRATION (do NOT inflate scores): 85-100 rare Pinterest/editorial standout; 72-84 strong postable; "
        "55-71 decent/strong alternative or fixable; 0-54 weak/unusable. "
        "Evaluate holistically across: "
        "(A) Visual appeal & vibe — immediately draws the eye, memorable moodboard quality; "
        "(B) Pose aesthetics — effortless, relaxed, confident, stylish or unconventional body language & hands; "
        "(C) Expression & personality — interesting, natural, candid mood (penalize awkward/open mouth, mid-motion grimace, accidental closed eyes); "
        "(D) Composition — interesting framing, negative space, perspective, outfit silhouette, subject-background interaction; "
        "(E) Lighting, color & mood — appealing shadows/highlights, tonal harmony, cinematic atmosphere; "
        "(F) Technical quality — safeguard only for genuinely unusable flaws (severe blur ruining mood, distorted hands). "
        "Never suggest changing the person's face or body shape. "
        "Identify the single strongest aesthetic_category from: "
        '["Pinterest lifestyle", "Cinematic night", "Moody editorial", "Candid", "Minimalist", '
        '"Street-style fashion", "Vintage film", "Warm nostalgic", "Dramatic shadow", "Relaxed gentleman"]. '
        "SEPARATE objective technical_quality (0-100) from aesthetic_appeal (0-100), overall_score, expression_score, posture_score, composition_score and style scores. "
        "Personal user preferences must NOT distort objective technical_quality. "
        "Also report confidence ('high', 'medium', or 'low') and uncertainty_reason ('' if high). "
        f"Score each of these 0-100: {', '.join(names)}. "
        + (f"'Custom' means how well it fits this style: {custom}. " if custom else "")
        + "Also provide: "
        "- potential_score (0-100): score this photo could realistically reach if its improvement_areas were edited; "
        "- crop_suggestions: list of 2-3 flattering crop variant names from "
        '["Original (Full)", "4:5 Head-Safe Top", "4:5 Centered", "1:1 Portrait Square", "Upper-Body Tight"]; '
        "- rejection_reasons: only for genuinely unusable faults (severe blur ruining the shot, accidental closed/mid-blink eyes, "
        "open/talking mouth or goofy unintentional expression, distorted hands/body); otherwise []. "
        'Reply with only JSON: {"overall_score": 0, "aesthetic_appeal": 0, "aesthetic_category": "", '
        '"technical_quality": 0, "expression_score": 0, "posture_score": 0, "composition_score": 0, '
        '"potential_score": 0, "confidence": "high", "uncertainty_reason": "", "scores": {}, "why": "", '
        '"strengths": [], "improvement_areas": [], "crop_suggestions": [], "recommended_styles": [], '
        '"rejection_reasons": [], "face_center": [0.5, 0.25]}.'
    )
    text = ai_pick.chat(
        client,
        _to_jpeg(small),
        prompt,
        max_completion_tokens=900,
        limiter=limiter,
        on_wait=on_wait,
    )
    report = ai_pick._extract_json(text, expect_list=False)
    if "overall_score" not in report or not isinstance(report.get("scores"), dict):
        raise ValueError("The model's reply is missing scores")
    return report


def _analyse_photos_batch(
    client,
    batch_items: list[tuple[str, Image.Image]],
    custom: str,
    limiter: ai_pick.RateLimiter,
    on_wait,
) -> dict[str, dict]:
    """Score up to 12 photos in ONE contact-sheet API call to maximize tokens & cut RPD."""
    if len(batch_items) == 1:
        ckey, img = batch_items[0]
        return {ckey: _analyse_photo(client, img, custom, limiter=limiter, on_wait=on_wait)}

    import cv2
    import numpy as np

    tiles = []
    idx_to_key: dict[int, str] = {}
    for idx, (ckey, img) in enumerate(batch_items, 1):
        idx_to_key[idx] = ckey
        rgb = np.array(img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        t = ai_pick.tile(bgr, idx, 540)
        tiles.append(t)

    per_row = 2 if len(tiles) <= 4 else (3 if len(tiles) <= 9 else 4)
    sheet_bytes = ai_pick._make_sheet(tiles, per_row)
    names = STYLES + EXTRA + (["Custom"] if custom else [])
    prompt = (
        "You are an AI aesthetic photo curator selecting Pinterest-worthy, Instagram-worthy, effortlessly cool "
        "fashion/lifestyle frames — NOT a technical sharpness detector or headshot evaluator. "
        "This contact sheet contains multiple photos numbered with yellow IDs (1, 2, ...). "
        "Do NOT rank a photo higher merely because it is brighter, sharper, centered, front-facing, or has a clean background. "
        "A slightly underexposed, grainy, or moody/cinematic photo or candid side-profile with great atmosphere, "
        "personality, and style can be FAR stronger than a sharp, well-lit, boring shot. "
        "CALIBRATION (do NOT inflate scores): 85-100 rare Pinterest/editorial standout; 72-84 strong postable; "
        "55-71 decent/strong alternative or fixable; 0-54 weak/unusable. "
        "Be STRICT — past feedback shows ~45% of borderline shots are rejected, so do NOT score filler or awkward shots >= 72. "
        "Compare the photos against each other: which has the strongest vibe, personality, effortless composition, and moodboard appeal? "
        "Evaluate holistically across: "
        "(A) Visual appeal & vibe; (B) Pose & body language; (C) Expression & personality "
        "(penalize awkward/open mouth, mid-motion grimace, accidental closed eyes); "
        "(D) Composition, silhouette & perspective; (E) Lighting, color & mood (cinematic/dark lighting is a plus when tasteful); "
        "(F) Technical quality as a safeguard only. "
        "Identify each photo's strongest aesthetic_category from: "
        '["Pinterest lifestyle", "Cinematic night", "Moody editorial", "Candid", "Minimalist", '
        '"Street-style fashion", "Vintage film", "Warm nostalgic", "Dramatic shadow", "Relaxed gentleman"]. '
        "Never suggest changing the person's face or body shape. "
        + build_prompt_preferences()
        + "SEPARATE objective technical_quality (0-100) from aesthetic_appeal (0-100), overall_score, expression_score, posture_score, composition_score and style scores. "
        "Personal user preferences must NOT distort objective technical_quality. "
        "Also report confidence ('high', 'medium', or 'low') and uncertainty_reason ('' if high). "
        f"Score each of these 0-100: {', '.join(names)}. "
        + (f"'Custom' means how well it fits this style: {custom}. " if custom else "")
        + "For each photo include: "
        "potential_score (0-100: score if improvement_areas were edited), "
        'crop_suggestions (2-3 from ["Original (Full)", "4:5 Head-Safe Top", "4:5 Centered", "1:1 Portrait Square", "Upper-Body Tight"]), '
        "and rejection_reasons (only for genuinely unusable faults: severe blur ruining the shot, closed eyes, open/talking mouth, "
        "goofy expression, distorted hands/body; else []). "
        'Reply with ONLY a JSON list, one object per yellow ID: '
        '[{"id": 1, "overall_score": 0, "aesthetic_appeal": 0, "aesthetic_category": "", '
        '"technical_quality": 0, "expression_score": 0, "posture_score": 0, "composition_score": 0, '
        '"potential_score": 0, "confidence": "high", "uncertainty_reason": "", "scores": {}, "why": "", '
        '"strengths": [], "improvement_areas": [], "crop_suggestions": [], "recommended_styles": [], '
        '"rejection_reasons": [], "face_center": [0.5, 0.25]}].'
    )
    max_out = min(6144, max(1600, 520 * len(batch_items)))
    text = ai_pick.chat(
        client,
        sheet_bytes,
        prompt,
        max_completion_tokens=max_out,
        limiter=limiter,
        on_wait=on_wait,
    )
    parsed = ai_pick._extract_json(text, expect_list=True)
    out: dict[str, dict] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        num = ai_pick._safe_int(item.get("id"))
        if num in idx_to_key and "overall_score" in item and isinstance(item.get("scores"), dict):
            item.pop("id", None)
            out[idx_to_key[num]] = item
    return out


def _frame_sharpness(img: Image.Image) -> float:
    """Fast local sharpness score (Laplacian variance) for duplicate tie-breaking."""
    try:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:  # noqa: BLE001
        return 0.0


def _dedupe_before_step3(
    pending: list[tuple[str, Path]],
    all_jpgs: list[Path],
    cached_reports: dict[str, dict],
    max_hamming: int = 4,
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Drop truly near-identical frames before Step 3 API scoring (keeps sharpest).

    Uses conservative 64-bit dHash Hamming distance (default <= 4 / 64 bits) so
    only near-identical bursts are skipped and distinct poses are always kept.
    """
    if not pending:
        return [], []

    # Seed anchor hashes from already-scored non-deduped frames so resume stays consistent
    anchor_hashes: list[tuple[str, str]] = []
    for p in all_jpgs:
        ckey = photo_cache_key(p.name)
        rep = cached_reports.get(ckey) or cached_reports.get(p.name)
        if not rep or rep.get("deduped_before_step3"):
            continue
        try:
            anchor_hashes.append((ckey, dhash_bits(_load_image(p))))
        except Exception:  # noqa: BLE001
            continue

    scored_items: list[tuple[str, Path, str, float]] = []
    for ckey, img_path in pending:
        try:
            im = _load_image(img_path)
            h = dhash_bits(im)
            sharp = _frame_sharpness(im)
        except Exception:  # noqa: BLE001
            h, sharp = "", 0.0
        scored_items.append((ckey, img_path, h, sharp))

    # Process sharpest pending frames first so each cluster keeps its sharpest shot
    kept_pending: list[tuple[str, Path]] = []
    skipped_keys: list[str] = []
    for ckey, img_path, h, _sharp in sorted(scored_items, key=lambda x: -x[3]):
        if h and any(hamming_distance(h, ah) <= max_hamming for _, ah in anchor_hashes):
            skipped_keys.append(ckey)
            continue
        if h:
            anchor_hashes.append((ckey, h))
        kept_pending.append((ckey, img_path))

    # Restore original filename order for deterministic batching
    kept_set = {ck for ck, _ in kept_pending}
    ordered_kept = [(ck, p) for ck, p in pending if ck in kept_set]
    return ordered_kept, skipped_keys


def _save_outputs_snapshot(run_dir: Path, custom: str, weights: dict[str, int], threshold: int = 70) -> None:
    idir = internal_dir_of(run_dir)
    extracted_dir = idir / "extracted"
    reasons_path = idir / "reasons.json"
    cached = _load_analysis_cache(run_dir, custom)
    reasons_map: dict[str, str] = {}
    if reasons_path.exists():
        try:
            for item in json.loads(reasons_path.read_text(encoding="utf-8")):
                if item.get("key") and item.get("why"):
                    reasons_map[str(item["key"])] = str(item["why"]).strip()
                elif item.get("id") is not None and item.get("why"):
                    reasons_map[f"frame{int(item['id'])}"] = str(item["why"]).strip()
        except Exception:  # noqa: BLE001
            pass

    photos = []
    for jpg in sorted(p for p in extracted_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS):
        ckey = photo_cache_key(jpg.name)
        report = cached.get(ckey) or cached.get(jpg.name)
        if report is None:
            continue
        img = _load_image(jpg)
        fp = photo_fingerprint(img)
        photos.append(
            {
                "name": jpg.name,
                "image": img,
                "hash": fp["dhash"],
                "fingerprint": fp,
                "report": report,
                "why": str(report.get("why") or reasons_map.get(ckey) or "").strip(),
            }
        )

    total = sum(weights.values())
    for p in photos:
        r = p["report"]
        ov = float(r.get("overall_score", 0) or 0)
        aes = r.get("aesthetic_appeal")
        aes_val = float(aes) if isinstance(aes, (int, float)) else ov
        # Aesthetic appeal leads final ranking (65/35 blend with overall when present)
        curated_base = (0.65 * aes_val + 0.35 * ov) if isinstance(aes, (int, float)) else ov
        p["match"] = (
            sum(r.get("scores", {}).get(s, 0) * w for s, w in weights.items()) / total
            if total
            else curated_base
        )

    # Stage 4: Separate hard-rejected / below-threshold vs qualifying, preserving strong alternatives
    qualifying = []
    rejected_or_low = []
    alt_floor = max(0, threshold - 10)
    alt_count = 0
    low_count = 0

    for p in photos:
        r = p["report"]
        why_ex = [str(w) for w in r.get("rejection_reasons", []) if str(w).strip()]
        ov = float(r.get("overall_score", 0) or 0)
        if not why_ex and ov >= threshold:
            p["status"] = "selected"
            qualifying.append(p)
        elif not why_ex and ov >= alt_floor:
            p["status"] = "alternate"
            p["excluded"] = [f"Strong alternative (score {ov:.0f}, below threshold {threshold})"]
            p["rank"] = None
            alt_count += 1
            rejected_or_low.append(p)
        else:
            if ov < threshold:
                why_ex.append(f"Below quality threshold of {threshold}")
            p["status"] = "excluded"
            p["excluded"] = why_ex
            p["rank"] = None
            low_count += 1
            rejected_or_low.append(p)

    # Quality-first, diversity-aware ranking across multi-signal fingerprints (dHash + composition + aspect)
    kept, near_dups = diversity_rank(qualifying, score_key="match", sim_threshold=0.84, penalty_weight=12.0)
    for rank_i, p in enumerate(kept, 1):
        p["excluded"] = []
        p["rank"] = rank_i
        p["status"] = "selected"
    for p in near_dups:
        sim_pct = int(round(float(p.get("max_sim_to_selected", 0.0)) * 100))
        p["excluded"] = [f"Near-duplicate of a higher-ranked photo ({sim_pct}% visual/composition match)"]
        p["rank"] = None
        p["status"] = "duplicate"

    ranked_dir = run_dir / "ranked"
    left_out_dir = idir / "left_out"
    ranked_dir.mkdir(parents=True, exist_ok=True)
    left_out_dir.mkdir(parents=True, exist_ok=True)
    for old in ranked_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)
    for old in left_out_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)

    for p in kept:
        # Save FULL original uncropped image so the user's face is never accidentally cut off
        (ranked_dir / f"{p['rank']:02d}_{Path(p['name']).stem}.jpg").write_bytes(_to_jpeg(p["image"], quality=95))
    for p in photos:
        if p["excluded"]:
            (left_out_dir / f"{Path(p['name']).stem}.jpg").write_bytes(_to_jpeg(p["image"], quality=92))

    def clean_entry(p: dict) -> dict:
        r = p["report"]
        rec = list(r.get("recommended_styles") or [])
        if not rec and isinstance(r.get("scores"), dict):
            s_scores = [(k, v) for k, v in r["scores"].items() if k in STYLES]
            rec = [k for k, _ in sorted(s_scores, key=lambda kv: -kv[1])[:3]]
        overall = round(float(r.get("overall_score", 0)), 1)
        pot = r.get("potential_score")
        potential = round(float(pot), 1) if isinstance(pot, (int, float)) else min(100.0, round(overall + (10 if r.get("improvement_areas") else 4), 1))
        crops = list(r.get("crop_suggestions") or ["Original (Full)", "4:5 Head-Safe Top", "1:1 Portrait Square"])
        out = {
            "photo_id": p["name"],
            "final_rank": p["rank"],
            "going_further": not p["excluded"],
            "selection_status": p.get("status", "selected" if not p["excluded"] else "excluded"),
            "overall_score": overall,
            "potential_score": potential,
            "why": p["why"],
            "crop_suggestions": crops,
            "recommended_styles": rec,
            "strengths": list(r.get("strengths") or []),
            "improvement_areas": list(r.get("improvement_areas") or []),
        }
        if p.get("max_sim_to_selected") is not None:
            out["max_sim_to_selected"] = p["max_sim_to_selected"]
        if p["excluded"]:
            out["excluded_because"] = list(p["excluded"])
        return out

    ordered = kept + near_dups + rejected_or_low
    (run_dir / "report.json").write_text(json.dumps([clean_entry(p) for p in ordered], indent=2), encoding="utf-8")
    append_activity_log(
        run_dir,
        "running",
        f"Selection snapshot: kept {len(kept)} ranked, {len(near_dups)} near-dup, {alt_count} strong alt, {low_count} excluded",
        f"Quality-first diversity ranking (threshold {threshold})",
    )


def _discover_videos(run_dir: Path, extra_videos: list[str] | None = None) -> list[Path]:
    """Find videos for a project from manifest.json, _internal/source/, or legacy chunks.json."""
    idir = internal_dir_of(run_dir)
    manifest = idir / "manifest.json"
    found: list[Path] = []
    seen = set()

    def add(p: Path) -> None:
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                found.append(p)

    for v in extra_videos or []:
        add(Path(v))
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for v in data.get("local_videos", []):
                add(Path(v))
        except Exception:  # noqa: BLE001
            pass
    source_dir = idir / "source"
    if source_dir.exists():
        for p in sorted(source_dir.iterdir()):
            add(p)
    chunks_path = idir / "chunks.json"
    if chunks_path.exists():
        try:
            vname = json.loads(chunks_path.read_text(encoding="utf-8")).get("video")
            if vname:
                add(idir / "source" / vname)
                add(run_dir.parent.parent / vname)
        except Exception:  # noqa: BLE001
            pass
    return found


def _run_job_for_provider(
    run_dir: Path,
    api_key: str,
    provider: str,
    custom: str,
    weights: dict[str, int],
    usage_path: Path,
    stop_event: threading.Event,
    extra_videos: list[str] | None = None,
    profile: str = "balanced",
) -> None:
    cfg = ai_pick.PROVIDERS.get(provider, ai_pick.PROVIDERS["groq"])
    idir = internal_dir_of(run_dir)
    extracted_dir = idir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    client = ai_pick.make_client(provider, api_key)
    try:
        setattr(client, "_stop_event", stop_event)
    except Exception:  # noqa: BLE001
        pass
    limiter = ai_pick.RateLimiter(
        state_path=usage_path,
        safe_rpm=cfg["safe_rpm"],
        safe_tpm=cfg["safe_tpm"],
        limit_rpd=cfg["limit_rpd"],
        limit_tpd=cfg["limit_tpd"],
        model=cfg["model"],
        api_key_hash=ai_pick.key_fingerprint(api_key),
    )

    videos = _discover_videos(run_dir, extra_videos=extra_videos)
    total_v = len(videos)
    multi_video = total_v > 1
    combined_reasons: list[dict] = []

    existing_reasons_path = idir / "reasons.json"
    if existing_reasons_path.exists() and not multi_video:
        try:
            combined_reasons = json.loads(existing_reasons_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            combined_reasons = []

    if multi_video:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        is_gemini_mv = str(provider).startswith("gemini")
        vid_workers = min(2, total_v) if is_gemini_mv else 1
        reasons_lock = threading.Lock()
        done_v = 0

        def _process_one_video(v_idx: int, v_path: Path) -> None:
            nonlocal done_v
            if stop_event.is_set():
                raise ai_pick.PausedByUserError("Paused by user.")
            prefix = f"Video {v_idx + 1} of {total_v} · "

            def on_pick_progress(frac: float, msg: str, idx: int = v_idx, pfx: str = prefix) -> None:
                with reasons_lock:
                    base_done = done_v
                overall = min(0.55, (base_done + frac) / max(1, total_v) * 0.55)
                write_status(
                    run_dir,
                    "running",
                    overall,
                    f"{pfx}{msg}",
                    f"Active model: {cfg['label']} · {vid_workers} video worker(s) · Profile: {profile}",
                )

            sub_dir = idir / "videos" / v_path.stem
            picked, _ = ai_pick.run(
                v_path,
                client,
                out_dir=sub_dir,
                limiter=limiter,
                resume=True,
                on_progress=on_pick_progress,
                profile=profile,
            )
            sub_extracted = sub_dir / "_internal" / "extracted"
            with reasons_lock:
                for p in picked:
                    fname = p.get("filename")
                    if not fname:
                        continue
                    src = sub_extracted / fname
                    if src.is_file():
                        dest_name = f"{v_path.stem}__frame{int(p['id'])}.jpg"
                        shutil.copy2(src, extracted_dir / dest_name)
                        combined_reasons.append(
                            {
                                "key": Path(dest_name).stem,
                                "id": p["id"],
                                "score": p.get("score", 0),
                                "why": p.get("why", ""),
                                "filename": dest_name,
                            }
                        )
                (idir / "reasons.json").write_text(json.dumps(combined_reasons, indent=2), encoding="utf-8")
                done_v += 1

        with ThreadPoolExecutor(max_workers=vid_workers) as pool:
            futures = [pool.submit(_process_one_video, i, vp) for i, vp in enumerate(videos)]
            try:
                for fut in as_completed(futures):
                    fut.result()
            except Exception:
                for pf in futures:
                    pf.cancel()
                raise
    else:
        for v_idx, v_path in enumerate(videos):
            if stop_event.is_set():
                raise ai_pick.PausedByUserError("Paused by user.")

            def on_pick_progress(frac: float, msg: str) -> None:
                write_status(
                    run_dir,
                    "running",
                    frac * 0.55,
                    msg,
                    f"Active model: {cfg['label']} · Profile: {profile} · You can pause or switch projects anytime.",
                )

            ai_pick.run(
                v_path,
                client,
                out_dir=run_dir,
                limiter=limiter,
                resume=True,
                on_progress=on_pick_progress,
                profile=profile,
            )

    all_jpgs = sorted(p for p in extracted_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    cached_reports = _load_analysis_cache(run_dir, custom)
    total_p = len(all_jpgs)

    if total_p == 0:
        write_status(run_dir, "done", 1.0, "Finished — no postable photos found.", "")
        return

    pending: list[tuple[str, Path]] = []
    for img_path in all_jpgs:
        ckey = photo_cache_key(img_path.name)
        if ckey not in cached_reports and img_path.name not in cached_reports:
            pending.append((ckey, img_path))

    pending, skipped_dupes = _dedupe_before_step3(pending, all_jpgs, cached_reports, max_hamming=4)
    if skipped_dupes:
        for dup_key in skipped_dupes:
            cached_reports[dup_key] = {
                "overall_score": 0,
                "technical_quality": 0,
                "potential_score": 0,
                "confidence": "high",
                "uncertainty_reason": "",
                "scores": {},
                "why": "Near-duplicate of a sharper frame (skipped before Step 3 API scoring).",
                "strengths": [],
                "improvement_areas": [],
                "crop_suggestions": [],
                "recommended_styles": [],
                "rejection_reasons": ["Near-duplicate of a sharper frame"],
                "face_center": [0.5, 0.25],
                "deduped_before_step3": True,
            }
        _save_analysis_cache(run_dir, custom, cached_reports)
        _save_outputs_snapshot(run_dir, custom, weights, threshold=70)
        write_status(
            run_dir,
            "running",
            0.55,
            f"Step 3 of 3 · Skipped {len(skipped_dupes)} near-duplicate frame(s) before scoring",
            f"Active model: {cfg['label']} · Kept sharpest frame in each burst.",
        )

    score_batch_size = 12 if str(provider).startswith("gemini") else 2
    batches = [pending[i:i + score_batch_size] for i in range(0, len(pending), score_batch_size)]
    total_b = max(1, len(batches))
    is_gemini = str(provider).startswith("gemini")
    step3_workers = min(3, len(batches)) if (is_gemini and len(batches) > 1) else 1

    if batches:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        cache_lock = threading.Lock()
        done_batches = 0

        def _score_batch(b_idx: int, batch: list[tuple[str, Path]]) -> tuple[int, dict[str, dict]]:
            if stop_event.is_set():
                raise ai_pick.PausedByUserError("Paused by user.")

            def on_wait(_wait_sec: float, msg: str) -> None:
                with cache_lock:
                    cur_frac = 0.55 + 0.45 * (done_batches / total_b)
                write_status(
                    run_dir,
                    "running",
                    cur_frac,
                    msg,
                    f"Active model: {cfg['label']} · Auto-pacing so requests don't fail.",
                )

            loaded = [(ckey, _load_image(img_path)) for ckey, img_path in batch]
            return b_idx, _analyse_photos_batch(client, loaded, custom, limiter=limiter, on_wait=on_wait)

        write_status(
            run_dir,
            "running",
            0.55,
            f"Step 3 of 3 · Scoring {len(batches)} batch(es) ({step3_workers} parallel, up to {score_batch_size}/call)",
            f"Active model: {cfg['label']}",
        )

        with ThreadPoolExecutor(max_workers=step3_workers) as pool:
            futures = {
                pool.submit(_score_batch, b_idx, batch): (b_idx, len(batch))
                for b_idx, batch in enumerate(batches)
            }
            try:
                for fut in as_completed(futures):
                    b_idx, b_len = futures[fut]
                    _, results = fut.result()
                    with cache_lock:
                        for ckey, report in results.items():
                            cached_reports[ckey] = report
                        _save_analysis_cache(run_dir, custom, cached_reports)
                        _save_outputs_snapshot(run_dir, custom, weights, threshold=70)
                        done_batches += 1
                        cur_frac = 0.55 + 0.45 * (done_batches / total_b)
                    write_status(
                        run_dir,
                        "running",
                        cur_frac,
                        f"Step 3 of 3 · Batch {done_batches} of {total_b} done ({b_len} photos scored)",
                        f"Active model: {cfg['label']} · {step3_workers} parallel worker(s)",
                    )
            except Exception:
                for pending_fut in futures:
                    pending_fut.cancel()
                raise

    _save_outputs_snapshot(run_dir, custom, weights, threshold=70)
    write_status(
        run_dir,
        "done",
        1.0,
        f"All done — {total_p} photos analysed and ranked",
        f"Finished with {cfg['label']} · Saved in {run_dir}",
    )


def _run_job(
    run_dir: Path,
    api_key: str,
    provider: str,
    custom: str,
    weights: dict[str, int],
    usage_path: Path,
    stop_event: threading.Event,
    extra_videos: list[str] | None = None,
    auto_switch: bool = False,
    fallback_keys: dict[str, str] | None = None,
    profile: str = "balanced",
) -> None:
    # Build ordered provider queue: primary first, then other keyed providers if auto_switch is enabled
    candidates: list[tuple[str, str]] = [(provider, api_key)]
    if auto_switch and fallback_keys:
        for p_id in ("gemini_flash", "gemini", "groq"):
            if p_id != provider and fallback_keys.get(p_id):
                candidates.append((p_id, fallback_keys[p_id]))

    last_err: Exception | None = None
    for idx, (cur_provider, cur_key) in enumerate(candidates):
        cur_usage = run_dir.parent / f"{cur_provider}_usage.json" if idx > 0 else usage_path
        try:
            _run_job_for_provider(
                run_dir,
                cur_key,
                cur_provider,
                custom,
                weights,
                cur_usage,
                stop_event,
                extra_videos=extra_videos,
                profile=profile,
            )
            return
        except ai_pick.PausedByUserError:
            cur = read_status(run_dir)
            write_status(
                run_dir,
                "paused",
                cur.get("progress", 0.0),
                "Paused by user",
                "Completed chunks are saved. Switch model in the sidebar and click Resume.",
            )
            return
        except ai_pick.RateLimitDailyError as e:
            last_err = e
            if auto_switch and idx + 1 < len(candidates):
                nxt = ai_pick.PROVIDERS[candidates[idx + 1][0]]["label"]
                write_status(
                    run_dir,
                    "running",
                    read_status(run_dir).get("progress", 0.05),
                    f"Limit reached — auto-switching to {nxt}...",
                    "Continuing from saved checkpoint.",
                )
                continue
            write_status(
                run_dir,
                "paused",
                read_status(run_dir).get("progress", 0.0),
                "Paused — daily limit reached",
                "All finished progress is saved. Switch provider in the sidebar and click Resume.",
                error=str(e),
            )
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            if auto_switch and idx + 1 < len(candidates):
                nxt = ai_pick.PROVIDERS[candidates[idx + 1][0]]["label"]
                write_status(
                    run_dir,
                    "running",
                    read_status(run_dir).get("progress", 0.05),
                    f"API error — auto-switching to {nxt}...",
                    f"Continuing from saved checkpoint. Last error: {last_err}",
                )
                continue
            write_status(
                run_dir,
                "error",
                read_status(run_dir).get("progress", 0.0),
                "Paused due to an error",
                "Completed progress is saved. Switch model or click Resume to continue.",
                error=str(last_err),
            )
            return


def start_project(
    run_dir: Path,
    api_key: str,
    provider: str = "gemini_flash",
    custom: str = "",
    weights: dict[str, int] | None = None,
    usage_path: Path | None = None,
    local_videos: list[str] | None = None,
    auto_switch: bool = False,
    fallback_keys: dict[str, str] | None = None,
    profile: str = "balanced",
) -> bool:
    """Start (or resume) a project in a background thread. Returns False if already running."""
    key = str(run_dir.resolve())
    with _LOCK:
        existing = _ACTIVE_THREADS.get(key)
        if existing and existing.is_alive():
            return False
        if usage_path is None:
            usage_path = run_dir.parent / f"{provider}_usage.json"
        stop_ev = threading.Event()
        _STOP_EVENTS[key] = stop_ev
        cfg = ai_pick.PROVIDERS.get(provider, ai_pick.PROVIDERS["gemini_flash"])
        write_status(
            run_dir,
            "running",
            0.01,
            f"Starting with {cfg['label']}...",
            "You can pause, switch models, or browse saved projects while this runs.",
        )
        t = threading.Thread(
            target=_run_job,
            args=(run_dir, api_key, provider, custom, dict(weights or {}), usage_path, stop_ev, local_videos, auto_switch, fallback_keys, profile),
            daemon=True,
            name=f"modelstudio-{run_dir.name}",
        )
        _ACTIVE_THREADS[key] = t
        t.start()
        return True
