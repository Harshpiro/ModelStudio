"""ModelStudio AI — FastAPI backend serving the modern animated web UI.

Run:
    python server.py
Then open:
    http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

import ai_pick
from editing import CROP_VARIANTS, PRESETS, apply_preset
from export import build_export_zip
import feedback
from intelligence import (
    PRIORITY_STYLES,
    dhash_bits,
    group_similar_photos,
    normalize_report,
)
import worker

APP_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = APP_DIR / "output"
WEB_DIR = APP_DIR / "web"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ModelStudio AI", version="2.0")

IMAGE_EXTS = worker.IMAGE_EXTS

_IMG_CACHE: dict[tuple[str, int, str, int], bytes] = {}
_DHASH_CACHE: dict[str, dict[str, list[Any]]] = {}


def _load_env_key(var_name: str) -> str:
    env_val = os.environ.get(var_name, "").strip().strip('"').strip("'")
    if env_val:
        return env_val
    for env_path in (APP_DIR / ".env", APP_DIR.parent / ".env", APP_DIR.parent / "practicezone" / ".env"):
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == var_name:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        os.environ[var_name] = val
                        return val
        except Exception:  # noqa: BLE001
            continue
    return ""


def _resolve_run(run_name: str) -> Path:
    d = (OUTPUT_ROOT / run_name).resolve()
    if d.parent != OUTPUT_ROOT.resolve() or not d.is_dir():
        raise HTTPException(status_code=404, detail="Project not found")
    return d


def _format_label(run_dir: Path) -> str:
    m = re.match(r"^(\d+)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2})_(.+)$", run_dir.name)
    if m:
        num, date_s, time_s, label = m.groups()
        try:
            when = datetime.strptime(f"{date_s}_{time_s}", "%Y-%m-%d_%H-%M").strftime("%d %b, %H:%M")
        except ValueError:
            when = f"{date_s} {time_s.replace('-', ':')}"
        return f"#{num} · {when} · {label}"
    return run_dir.name


def _run_summary(run_dir: Path) -> dict[str, Any]:
    st_data = worker.read_status(run_dir)
    running = worker.is_running(run_dir)
    state = "running" if running else (
        "paused" if st_data.get("state") in ("paused", "running") else st_data.get("state", "done")
    )
    ranked_dir = run_dir / "ranked"
    ranked_count = len(list(ranked_dir.glob("*.jpg"))) if ranked_dir.exists() else 0
    return {
        "name": run_dir.name,
        "label": _format_label(run_dir),
        "state": state,
        "running": running,
        "ranked_count": ranked_count,
        "progress": float(st_data.get("progress", 0.0)),
        "headline": st_data.get("headline", ""),
        "detail": st_data.get("detail", ""),
        "error": st_data.get("error", ""),
    }


def _dhash_str(img: Image.Image) -> str:
    return dhash_bits(img)


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def _load_dhash_cache(run_dir: Path) -> dict[str, list[Any]]:
    key = run_dir.name
    if key in _DHASH_CACHE:
        return _DHASH_CACHE[key]
    p = run_dir / "_internal" / "dhash_cache.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _DHASH_CACHE[key] = data
                return data
        except Exception:  # noqa: BLE001
            pass
    _DHASH_CACHE[key] = {}
    return _DHASH_CACHE[key]


def _save_dhash_cache(run_dir: Path, cache: dict[str, list[Any]]) -> None:
    p = run_dir / "_internal" / "dhash_cache.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _load_photos(run_dir: Path) -> list[dict[str, Any]]:
    idir = run_dir / "_internal"
    extracted_dir = idir / "extracted"
    if not extracted_dir.exists():
        return []
    cache_path = idir / "analysis_cache.json"
    reports: dict[str, dict] = {}
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data.get("reports"), dict):
                reports = data["reports"]
        except Exception:  # noqa: BLE001
            pass

    dhash_cache = _load_dhash_cache(run_dir)
    dhash_dirty = False
    vote_map = feedback.get_vote_map()
    items: list[dict[str, Any]] = []
    for p in sorted(extracted_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        ckey = worker.photo_cache_key(p.name)
        rep = reports.get(ckey) or reports.get(p.name)
        if not isinstance(rep, dict):
            continue
        try:
            st = p.stat()
            sig = [int(st.st_mtime_ns), int(st.st_size)]
            cached_entry = dhash_cache.get(p.name)
            if isinstance(cached_entry, list) and len(cached_entry) == 3 and cached_entry[0] == sig[0] and cached_entry[1] == sig[1]:
                h = str(cached_entry[2])
            else:
                with Image.open(p) as im:
                    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    h = _dhash_str(im_rgb)
                dhash_cache[p.name] = [sig[0], sig[1], h]
                dhash_dirty = True
        except Exception:  # noqa: BLE001
            h = "0" * 64
        vote_rec = vote_map.get(p.stem) or {}
        norm = normalize_report(rep)
        items.append({
            "id": p.stem,
            "name": p.name,
            **norm,
            "hash": h,
            "vote": vote_rec.get("vote"),
            "feedback": vote_rec if vote_rec else None,
        })
    if dhash_dirty:
        _save_dhash_cache(run_dir, dhash_cache)
    return items


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/meta")
def meta():
    return {
        "presets": PRESETS,
        "styles": PRIORITY_STYLES,
        "crop_variants": CROP_VARIANTS,
        "positive_tags": feedback.QUICK_TAGS_GOOD,
        "negative_tags": feedback.QUICK_TAGS_BAD,
        "providers": [
            {"id": k, "label": v["label"]}
            for k, v in ai_pick.PROVIDERS.items()
        ],
        "sampling_profiles": [
            {"id": k, "label": v["label"]}
            for k, v in ai_pick.SAMPLING_PROFILES.items()
        ],
        "feedback_summary": feedback.build_summary(),
    }


@app.get("/api/runs")
def list_runs():
    runs = sorted(
        (d for d in OUTPUT_ROOT.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)),
        key=lambda d: d.name,
        reverse=True,
    )
    return {"runs": [_run_summary(d) for d in runs]}


@app.get("/api/runs/{run_name}")
def get_run(run_name: str):
    run_dir = _resolve_run(run_name)
    photos = _load_photos(run_dir)
    # Multi-stage grouping facade (dHash now; embeddings ready in similarity_engine)
    groups = group_similar_photos(photos, max_hamming=10)
    ordered = sorted(photos, key=lambda x: -x["overall"])
    return {
        "run": _run_summary(run_dir),
        "photos": ordered,
        "groups": groups,
        "logs": worker.read_activity_log(run_dir, limit=200),
    }


@app.get("/api/runs/{run_name}/logs")
def get_run_logs(run_name: str, limit: int = Query(200, ge=1, le=2000)):
    run_dir = _resolve_run(run_name)
    return {"logs": worker.read_activity_log(run_dir, limit=limit)}


@app.get("/api/image/{run_name}/{filename}")
def get_image(
    run_name: str,
    filename: str,
    preset: str = Query("Original"),
    max_size: int = Query(900, ge=200, le=2000),
):
    run_dir = _resolve_run(run_name)
    img_path = (run_dir / "_internal" / "extracted" / filename).resolve()
    if not img_path.is_file() or run_dir.resolve() not in img_path.parents:
        raise HTTPException(status_code=404, detail="Image not found")
    mtime = img_path.stat().st_mtime_ns
    key = (str(img_path), mtime, preset, max_size)
    cached = _IMG_CACHE.get(key)
    if cached is not None:
        return Response(content=cached, media_type="image/jpeg")

    with Image.open(img_path) as im:
        out = ImageOps.exif_transpose(im).convert("RGB")
        out.thumbnail((max_size, max_size), Image.LANCZOS)
        if preset and preset != "Original":
            out = apply_preset(out, preset)
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=86)
        raw = buf.getvalue()
    if len(_IMG_CACHE) > 250:
        _IMG_CACHE.clear()
    _IMG_CACHE[key] = raw
    return Response(content=raw, media_type="image/jpeg")


class FeedbackBody(BaseModel):
    photo_id: str
    vote: str
    tags: list[str] = []
    preferred_styles: list[str] = []
    feedback_type: str = ""
    custom_note: str = ""
    mismatched_style: str = ""


@app.post("/api/feedback")
def post_feedback(body: FeedbackBody):
    entry = feedback.record_vote(
        body.photo_id,
        body.vote,
        tags=body.tags,
        preferred_styles=body.preferred_styles,
        feedback_type=body.feedback_type,
        custom_note=body.custom_note,
        mismatched_style=body.mismatched_style,
    )
    return {"saved": entry, "summary": feedback.build_summary()}


@app.delete("/api/feedback/{photo_id}")
def undo_feedback(photo_id: str):
    removed = feedback.delete_vote(photo_id)
    return {"removed": removed, "photo_id": photo_id, "summary": feedback.build_summary()}


class ExportBody(BaseModel):
    photo_ids: list[str] = []
    crop_choices: dict[str, str] = {}
    preset: str = "Original"
    include_originals: bool = True
    include_crop_variants: bool = True
    include_json_report: bool = True


@app.post("/api/runs/{run_name}/export")
async def export_run(run_name: str, body: ExportBody):
    run_dir = _resolve_run(run_name)
    all_photos = _load_photos(run_dir)
    if body.photo_ids:
        wanted = set(body.photo_ids)
        selected = [p for p in all_photos if p["id"] in wanted or p["name"] in wanted]
    else:
        selected = all_photos
    if not selected:
        raise HTTPException(status_code=400, detail="No matching photos selected for export.")

    clean_records = [{k: v for k, v in p.items() if k != "hash"} for p in selected]
    zip_bytes = await asyncio.to_thread(
        build_export_zip,
        run_dir,
        clean_records,
        crop_choices=body.crop_choices,
        preset=body.preset,
        include_originals=body.include_originals,
        include_crop_variants=body.include_crop_variants,
        include_json_report=body.include_json_report,
    )
    filename = f"{run_dir.name}_ModelStudio_Export.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _configured_rpd_limit(provider_id: str, cfg: dict[str, Any], saved: dict[str, Any]) -> int:
    env_override = os.environ.get(f"{provider_id.upper()}_RPD", "").strip()
    if env_override.isdigit() and int(env_override) > 0:
        return int(env_override)
    if isinstance(saved.get("limit_rpd"), (int, float)) and int(saved["limit_rpd"]) > 0:
        return int(saved["limit_rpd"])
    return int(cfg.get("limit_rpd", 100))


@app.get("/api/usage")
def get_usage(run_name: str = Query("")):
    today = datetime.now().strftime("%Y-%m-%d")
    providers_out: list[dict[str, Any]] = []
    for pid, cfg in ai_pick.PROVIDERS.items():
        usage_path = OUTPUT_ROOT / f"{pid}_usage.json"
        saved: dict[str, Any] = {}
        if usage_path.is_file():
            try:
                saved = json.loads(usage_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                saved = {}
        same_day = saved.get("date") == today
        requests_used = int(saved.get("requests", 0)) if same_day else 0
        tokens_used = int(saved.get("tokens", 0)) if same_day else 0
        limit_rpd = _configured_rpd_limit(pid, cfg, saved)
        limit_tpd = int(saved.get("limit_tpd") or cfg.get("limit_tpd", 200_000))
        providers_out.append({
            "id": pid,
            "label": cfg["label"],
            "model": saved.get("model") or cfg["model"],
            "date": saved.get("date") or today,
            "requests": requests_used,
            "limit_rpd": limit_rpd,
            "remaining_rpd": max(0, limit_rpd - requests_used),
            "pct_rpd": round(min(100.0, (requests_used / limit_rpd) * 100.0), 1) if limit_rpd > 0 else 0.0,
            "tokens": tokens_used,
            "limit_tpd": limit_tpd,
            "failed_requests": int(saved.get("failed_requests", 0)) if same_day else 0,
            "retries": int(saved.get("retries", 0)) if same_day else 0,
            "avg_latency_ms": saved.get("avg_latency_ms"),
        })

    chunks: list[dict[str, Any]] = []
    if run_name:
        try:
            rdir = _resolve_run(run_name)
            idir = rdir / "_internal"
            p1_done = 0
            p1_total = 0
            chunks_file = idir / "chunks.json"
            if chunks_file.is_file():
                cdata = json.loads(chunks_file.read_text(encoding="utf-8"))
                if isinstance(cdata.get("pass1_done"), dict):
                    p1_done = len(cdata["pass1_done"])
                plan = cdata.get("plan") or {}
                p1_total = max(p1_done, int(plan.get("est_p1_calls", p1_done) or p1_done))
            scored_count = 0
            cache_file = idir / "analysis_cache.json"
            if cache_file.is_file():
                ac = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(ac.get("reports"), dict):
                    scored_count = len(ac["reports"])
            extracted_count = len(list((idir / "extracted").glob("*"))) if (idir / "extracted").is_dir() else 0
            st_data = worker.read_status(rdir)
            chunks = [
                {
                    "stage": "Frame selection",
                    "requests": p1_done,
                    "detail": f"{p1_done}/{p1_total} chunk(s)" if p1_total else f"{p1_done} chunk(s)",
                    "status": "Complete" if (p1_total and p1_done >= p1_total) or (p1_done > 0 and not worker.is_running(rdir)) else ("Running" if worker.is_running(rdir) else "Not started"),
                },
                {
                    "stage": "Photo scoring",
                    "requests": scored_count,
                    "detail": f"{scored_count}/{extracted_count} photo(s)" if extracted_count else f"{scored_count} photo(s)",
                    "status": "Complete" if extracted_count and scored_count >= extracted_count else ("Partial" if scored_count > 0 else "Not started"),
                },
                {
                    "stage": "Metadata & grouping",
                    "requests": 1 if scored_count > 0 else 0,
                    "detail": "Local (0 extra API calls)",
                    "status": "Complete" if scored_count > 0 else "Not started",
                },
                {
                    "stage": "Editing",
                    "requests": 0,
                    "detail": st_data.get("state", "local presets only"),
                    "status": "Not started",
                },
            ]
        except HTTPException:
            chunks = []
        except Exception:  # noqa: BLE001
            chunks = []

    return {
        "date": today,
        "providers": providers_out,
        "chunks": chunks,
        "note": "RPD limits are configurable via GEMINI_FLASH_RPD / GEMINI_RPD / GROQ_RPD environment variables.",
    }


@app.post("/api/runs/{run_name}/pause")
def pause_run(run_name: str):
    run_dir = _resolve_run(run_name)
    active = worker.pause_project(run_dir)
    return {"paused": True, "was_active": active}


@app.post("/api/runs/{run_name}/resume")
def resume_run(
    run_name: str,
    provider: str = Query("gemini"),
    profile: str = Query("balanced"),
):
    run_dir = _resolve_run(run_name)
    prov = provider if provider in ai_pick.PROVIDERS else "gemini"
    prof = profile if profile in ai_pick.SAMPLING_PROFILES else "balanced"
    env_var = ai_pick.PROVIDERS[prov]["env_var"]
    api_key = _load_env_key(env_var)
    if not api_key:
        raise HTTPException(status_code=400, detail=f"Missing {env_var} in .env")
    worker.start_project(
        run_dir,
        api_key,
        provider=prov,
        profile=prof,
        usage_path=OUTPUT_ROOT / f"{prov}_usage.json",
        auto_switch=True,
        fallback_keys={
            "gemini": _load_env_key("GEMINI_API_KEY"),
            "gemini_flash": _load_env_key("GEMINI_API_KEY"),
            "groq": _load_env_key("GROQ_API_KEY"),
        },
    )
    return {"started": True, "provider": prov, "profile": prof}


@app.get("/api/local-videos")
def local_videos():
    vids = []
    seen: set[str] = set()
    for folder in (APP_DIR, APP_DIR.parent):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in worker.VIDEO_EXTS and p.name not in seen:
                seen.add(p.name)
                vids.append({
                    "name": p.name,
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                })
    return {"videos": vids}


def _next_run_dir(project_name: str) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nums: list[int] = []
    for d in OUTPUT_ROOT.iterdir():
        if d.is_dir():
            m = re.match(r"^(\d+)_", d.name)
            if m:
                nums.append(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(project_name).stem).strip("._-") or "project"
    candidate = OUTPUT_ROOT / f"{nxt:02d}_{ts}_{slug}"
    while candidate.exists():
        nxt += 1
        candidate = OUTPUT_ROOT / f"{nxt:02d}_{ts}_{slug}"
    return candidate


@app.post("/api/runs/new")
async def create_new_run(
    project_name: str = Form("project"),
    provider: str = Form("gemini"),
    profile: str = Form("balanced"),
    custom_style: str = Form(""),
    local_video_paths: str = Form("[]"),
    files: list[UploadFile] = File(default=[]),
):
    prov = provider if provider in ai_pick.PROVIDERS else "gemini"
    prof = profile if profile in ai_pick.SAMPLING_PROFILES else "balanced"
    env_var = ai_pick.PROVIDERS[prov]["env_var"]
    api_key = _load_env_key(env_var)
    if not api_key:
        raise HTTPException(status_code=400, detail=f"Missing {env_var} in .env")

    try:
        chosen_local = json.loads(local_video_paths) if local_video_paths else []
    except Exception:  # noqa: BLE001
        chosen_local = []

    if not files and not chosen_local:
        raise HTTPException(status_code=400, detail="Please upload at least one photo/video or select a local video.")

    run_dir = _next_run_dir(project_name or "project")
    idir = run_dir / "_internal"
    source_dir = idir / "source"
    extracted_dir = idir / "extracted"
    source_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        if not f.filename:
            continue
        dest = source_dir / Path(f.filename).name
        raw = await f.read()
        dest.write_bytes(raw)
        if dest.suffix.lower() in IMAGE_EXTS:
            (extracted_dir / dest.name).write_bytes(raw)

    manifest = {
        "project_name": project_name,
        "local_videos": [str(p) for p in chosen_local],
        "custom_style": custom_style.strip(),
        "profile": prof,
        "weights": {},
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (idir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    worker.start_project(
        run_dir,
        api_key,
        provider=prov,
        profile=prof,
        custom=custom_style.strip(),
        usage_path=OUTPUT_ROOT / f"{prov}_usage.json",
        local_videos=[str(p) for p in chosen_local],
        auto_switch=True,
        fallback_keys={
            "gemini": _load_env_key("GEMINI_API_KEY"),
            "gemini_flash": _load_env_key("GEMINI_API_KEY"),
            "groq": _load_env_key("GROQ_API_KEY"),
        },
    )
    return {"created": True, "run": _run_summary(run_dir)}


@app.post("/api/runs/{run_name}/rerun")
def rerun_project(
    run_name: str,
    provider: str = Query("gemini"),
    profile: str = Query("balanced"),
):
    run_dir = _resolve_run(run_name)
    prov = provider if provider in ai_pick.PROVIDERS else "gemini"
    prof = profile if profile in ai_pick.SAMPLING_PROFILES else "balanced"
    env_var = ai_pick.PROVIDERS[prov]["env_var"]
    api_key = _load_env_key(env_var)
    if not api_key:
        raise HTTPException(status_code=400, detail=f"Missing {env_var} in .env")

    videos = worker._discover_videos(run_dir)
    old_source = run_dir / "_internal" / "source"
    old_extracted = run_dir / "_internal" / "extracted"
    source_images: list[Path] = []
    if old_source.exists():
        for f in sorted(old_source.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                source_images.append(f)
    # Fallback: if an older run has no videos & no _internal/source images, reuse its extracted frames
    if not videos and not source_images and old_extracted.exists():
        source_images = sorted(
            f for f in old_extracted.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )

    if not videos and not source_images:
        raise HTTPException(
            status_code=400,
            detail="No source videos or photos found in this project to re-run.",
        )

    base = re.sub(r"^\d+_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_", "", run_dir.name)
    new_dir = _next_run_dir(f"{base}_{prov}")
    new_idir = new_dir / "_internal"
    (new_idir / "extracted").mkdir(parents=True, exist_ok=True)
    (new_idir / "source").mkdir(parents=True, exist_ok=True)
    for f in source_images:
        (new_idir / "extracted" / f.name).write_bytes(f.read_bytes())

    manifest = {
        "project_name": f"{base}_{prov}",
        "local_videos": [str(v) for v in videos],
        "custom_style": "",
        "profile": prof,
        "weights": {},
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (new_idir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    worker.start_project(
        new_dir,
        api_key,
        provider=prov,
        profile=prof,
        usage_path=OUTPUT_ROOT / f"{prov}_usage.json",
        local_videos=[str(v) for v in videos],
        auto_switch=True,
        fallback_keys={
            "gemini": _load_env_key("GEMINI_API_KEY"),
            "gemini_flash": _load_env_key("GEMINI_API_KEY"),
            "groq": _load_env_key("GROQ_API_KEY"),
        },
    )
    return {"started": True, "run": _run_summary(new_dir)}


def _force_rmtree(path: Path) -> None:
    """Remove a directory tree reliably on Windows (handles read-only attrs & brief locks)."""
    import stat
    import time

    def _on_err(func, p, _exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:  # noqa: BLE001
            pass

    last_err: Exception | None = None
    for attempt in range(4):
        if not path.exists():
            return
        try:
            shutil.rmtree(path, onerror=_on_err)
        except Exception as e:  # noqa: BLE001
            last_err = e
        if not path.exists():
            return
        time.sleep(0.25 * (attempt + 1))

    if path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete folder (a file may be open in another app): {last_err or path.name}",
        )


@app.delete("/api/runs/{run_name}")
def delete_run(run_name: str):
    run_dir = _resolve_run(run_name)
    if worker.is_running(run_dir):
        st = worker.read_status(run_dir).get("state", "")
        if worker.is_stop_requested(run_dir) or st == "paused":
            stopped = worker.wait_for_stop(run_dir, timeout=4.0)
            if not stopped:
                raise HTTPException(
                    status_code=409,
                    detail="Project is still finishing its last API call — wait a couple seconds and click Delete again.",
                )
        else:
            raise HTTPException(status_code=409, detail="Pause the project before deleting.")
    _force_rmtree(run_dir)
    _DHASH_CACHE.pop(run_name, None)
    # Drop cached thumbnails belonging to this run
    stale_keys = [k for k in _IMG_CACHE if k[0].startswith(f"{run_name}/")]
    for k in stale_keys:
        _IMG_CACHE.pop(k, None)
    return {"deleted": run_name}


app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=os.environ.get("MODELSTUDIO_RELOAD", "1") != "0",
    )
