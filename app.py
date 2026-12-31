"""ModelStudio AI: multi-project background photo curation app.

Setup:  python -m pip install streamlit groq pillow opencv-python numpy
Run:    python -m streamlit run app.py

Output layout per project:
  output/01_2026-12-31_11-58_<name>/
    ranked/       -> Final photos that passed the quality threshold
    report.json   -> Clean per-photo reasoning, recommended styles, strengths & improvement areas
    _internal/    -> Hidden working files (source, shortlisted, extracted, left_out, checkpoints)
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

import ai_pick
import feedback
from editing import presets
import worker

APP_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = APP_DIR / "output"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def usage_path_for(provider: str) -> Path:
    return OUTPUT_ROOT / f"{provider}_usage.json"

VIDEO_EXTS = worker.VIDEO_EXTS
IMAGE_EXTS = worker.IMAGE_EXTS
STYLES = worker.STYLES
EXTRA = worker.EXTRA


def load_dotenv_key(var_name: str = "GROQ_API_KEY") -> tuple[str, str]:
    env_val = os.environ.get(var_name, "").strip().strip('"').strip("'")
    if env_val:
        return env_val, "environment variable"
    for env_path in (APP_DIR / ".env", APP_DIR.parent / ".env", APP_DIR.parent / "practicezone" / ".env"):
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() == var_name:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        os.environ[var_name] = val
                        return val, str(env_path)
        except Exception:  # noqa: BLE001
            continue
    return "", ""


def internal_dir_of(run_dir: Path) -> Path:
    return run_dir / "_internal"


def safe_slug(name: str) -> str:
    stem = Path(name).stem
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return slug or "project"


def next_run_dir(project_name: str) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nums: list[int] = []
    for d in OUTPUT_ROOT.iterdir():
        if d.is_dir():
            m = re.match(r"^(\d+)_", d.name)
            if m:
                nums.append(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    candidate = OUTPUT_ROOT / f"{nxt:02d}_{ts}_{safe_slug(project_name)}"
    while candidate.exists():
        nxt += 1
        candidate = OUTPUT_ROOT / f"{nxt:02d}_{ts}_{safe_slug(project_name)}"
    return candidate


def format_run_label(run_dir: Path) -> str:
    name = run_dir.name
    m = re.match(r"^(\d+)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2})_(.+)$", name)
    if m:
        num, date_s, time_s, label = m.groups()
        try:
            dt = datetime.strptime(f"{date_s}_{time_s}", "%Y-%m-%d_%H-%M")
            when = dt.strftime("%d %b, %H:%M")
        except ValueError:
            when = f"{date_s} {time_s.replace('-', ':')}"
        prefix = f"#{num} · {when} · {label}"
    else:
        prefix = name

    st_data = worker.read_status(run_dir)
    if worker.is_running(run_dir):
        return f"⏳ {prefix} (running)"
    if st_data.get("state") in ("paused", "running"):
        return f"⏸ {prefix} (paused)"
    if st_data.get("state") == "error":
        return f"⚠ {prefix} (needs resume)"
    ranked_count = len(list((run_dir / "ranked").glob("*.jpg"))) if (run_dir / "ranked").exists() else 0
    return f"{prefix} ({ranked_count} ranked)" if ranked_count else prefix


def load_image(source: Path | bytes) -> Image.Image:
    stream = source if isinstance(source, Path) else io.BytesIO(source)
    return ImageOps.exif_transpose(Image.open(stream)).convert("RGB")


def to_jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


CROP_VARIANTS = [
    "Original (Full)",
    "4:5 Head-Safe Top",
    "4:5 Centered",
    "1:1 Portrait Square",
    "Upper-Body Tight",
]


def apply_crop_variant(img: Image.Image, variant: str = "Original (Full)") -> Image.Image:
    """Apply a user-chosen, head-safe crop variant. Never cuts off the top of the head/face."""
    if not variant or variant == "Original (Full)":
        return img
    w, h = img.size
    if variant == "4:5 Head-Safe Top":
        cw, ch = min(w, h * 4 // 5), min(h, w * 5 // 4)
        x = (w - cw) // 2
        y = 0  # Anchored to top so face/head is always preserved
        return img.crop((x, y, x + cw, y + ch))
    if variant == "4:5 Centered":
        cw, ch = min(w, h * 4 // 5), min(h, w * 5 // 4)
        x = (w - cw) // 2
        y = min(max(0, int((h - ch) * 0.2)), h - ch)  # Slight top bias
        return img.crop((x, y, x + cw, y + ch))
    if variant == "1:1 Portrait Square":
        s = min(w, h)
        x = (w - s) // 2
        y = 0  # Top-anchored square portrait
        return img.crop((x, y, x + s, y + s))
    if variant == "Upper-Body Tight":
        cw = int(w * 0.82)
        ch = min(h, int(cw * 1.25))
        x = (w - cw) // 2
        y = 0
        return img.crop((x, y, x + cw, y + ch))
    return img


def potential_score_of(p: dict) -> float:
    r = p["report"]
    overall = float(r.get("overall_score", 0))
    pot = r.get("potential_score")
    if isinstance(pot, (int, float)):
        return round(min(100.0, max(overall, float(pot))), 1)
    boost = 10.0 if r.get("improvement_areas") else 4.0
    return round(min(100.0, overall + boost), 1)


def group_similar_photos(kept: list[dict], max_dist: int = 52) -> list[dict]:
    """Cluster similar poses together so redundant shots stay tucked under their group leader."""
    groups: list[dict] = []
    for p in kept:
        placed = False
        for g in groups:
            leader = g["leader"]
            dist = sum(a != b for a, b in zip(p["hash"], leader["hash"]))
            if dist <= max_dist:
                g["members"].append(p)
                placed = True
                break
        if not placed:
            groups.append({"id": p["id"], "leader": p, "members": [p]})
    return groups


def dhash(img: Image.Image) -> list[bool]:
    g = list(img.convert("L").resize((17, 16)).getdata())
    return [g[r * 17 + c] > g[r * 17 + c + 1] for r in range(16) for c in range(16)]


def rank_photos(photos: list[dict], weights: dict[str, int], threshold: int) -> list[dict]:
    total = sum(weights.values())
    for p in photos:
        r = p["report"]
        p["match"] = (
            sum(r.get("scores", {}).get(s, 0) * w for s, w in weights.items()) / total
            if total
            else float(r.get("overall_score", 0))
        )
        p["potential"] = potential_score_of(p)
    kept: list[dict] = []
    for p in sorted(photos, key=lambda x: x["match"], reverse=True):
        r = p["report"]
        why = [str(w) for w in r.get("rejection_reasons", []) if str(w).strip()]
        if float(r.get("overall_score", 0)) < threshold:
            why.append(f"Below quality threshold of {threshold}")
        p["excluded"] = why
        p["rank"] = None
        if not why:
            kept.append(p)
            p["rank"] = len(kept)
    return kept


def clean_report_of(p: dict) -> dict:
    r = p["report"]
    rec_styles = list(r.get("recommended_styles") or [])
    if not rec_styles and isinstance(r.get("scores"), dict):
        style_scores = [(k, v) for k, v in r["scores"].items() if k in STYLES]
        rec_styles = [k for k, _ in sorted(style_scores, key=lambda kv: -kv[1])[:3]]
    crops = list(r.get("crop_suggestions") or ["Original (Full)", "4:5 Head-Safe Top", "1:1 Portrait Square"])
    entry = {
        "photo_id": p["name"],
        "final_rank": p["rank"],
        "going_further": not p["excluded"],
        "overall_score": round(float(r.get("overall_score", 0)), 1),
        "potential_score": potential_score_of(p),
        "why": (p.get("why") or r.get("why") or "").strip(),
        "crop_suggestions": crops,
        "recommended_styles": rec_styles,
        "strengths": list(r.get("strengths") or []),
        "improvement_areas": list(r.get("improvement_areas") or []),
    }
    if p["excluded"]:
        entry["excluded_because"] = list(p["excluded"])
    return entry


def save_grouped_outputs(run_dir: Path, photos: list[dict], kept: list[dict]) -> None:
    if worker.is_running(run_dir):
        return
    ranked_dir = run_dir / "ranked"
    left_out_dir = internal_dir_of(run_dir) / "left_out"
    ranked_dir.mkdir(parents=True, exist_ok=True)
    left_out_dir.mkdir(parents=True, exist_ok=True)
    for old in ranked_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)
    for old in left_out_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)
    crop_choices = st.session_state.get("crop_choices", {})
    for p in kept:
        choice = crop_choices.get(p["id"], "Original (Full)")
        full_img = load_image(p["path"])
        out_img = apply_crop_variant(full_img, choice)
        (ranked_dir / f"{p['rank']:02d}_{Path(p['name']).stem}.jpg").write_bytes(to_jpeg(out_img, quality=95))
    for p in photos:
        if p["excluded"]:
            full_img = load_image(p["path"])
            (left_out_dir / f"{Path(p['name']).stem}.jpg").write_bytes(to_jpeg(full_img, quality=92))
    ordered = kept + [p for p in photos if p["excluded"]]
    (run_dir / "report.json").write_text(json.dumps([clean_report_of(p) for p in ordered], indent=2), encoding="utf-8")


def build_zip(photos: list[dict], chosen: list[dict], preset: str = "Original") -> bytes:
    buf = io.BytesIO()
    crop_choices = st.session_state.get("crop_choices", {})
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("report.json", json.dumps([clean_report_of(p) for p in photos], indent=2))
        for p in chosen:
            if p["rank"] is None:
                continue
            choice = crop_choices.get(p["id"], "Original (Full)")
            full_img = load_image(p["path"])
            cropped = apply_crop_variant(full_img, choice)
            styled = presets.apply_preset(cropped, preset)
            z.writestr(
                f"ranked/{p['rank']:02d}_{Path(p['name']).stem}.jpg",
                to_jpeg(styled, quality=95),
            )
    return buf.getvalue()


def list_local_videos() -> list[Path]:
    return sorted(
        [p for p in APP_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS],
        key=lambda p: p.name.lower(),
    )


def list_saved_runs() -> list[Path]:
    if not OUTPUT_ROOT.exists():
        return []

    def sort_key(d: Path):
        m = re.match(r"^(\d+)_", d.name)
        return (int(m.group(1)) if m else 0, d.stat().st_mtime)

    return sorted(
        [d for d in OUTPUT_ROOT.iterdir() if d.is_dir() and internal_dir_of(d).exists()],
        key=sort_key,
        reverse=True,
    )


@st.cache_data(show_spinner=False)
def _load_image_and_thumb(path_str: str, mtime_ns: int, thumb_width: int = 640) -> tuple[Image.Image, list[bool]]:
    """Cache fast UI thumbnail + dhash per file version so reruns are instant."""
    img = ImageOps.exif_transpose(Image.open(path_str)).convert("RGB")
    g = list(img.convert("L").resize((17, 16)).getdata())
    h = [g[r * 17 + c] > g[r * 17 + c + 1] for r in range(16) for c in range(16)]
    if img.width > thumb_width:
        nh = max(1, int(img.height * thumb_width / img.width))
        thumb = img.resize((thumb_width, nh), Image.LANCZOS)
    else:
        thumb = img
    return thumb, h


@st.cache_data(show_spinner=False)
def _apply_preview_cached(path_str: str, mtime_ns: int, crop_variant: str, preset: str) -> bytes:
    """Cache rendered preview JPEG bytes so switching presets/sliders never stalls."""
    thumb, _ = _load_image_and_thumb(path_str, mtime_ns, thumb_width=640)
    cropped = apply_crop_variant(thumb, crop_variant)
    styled = presets.apply_preset(cropped, preset)
    return to_jpeg(styled, quality=85)


def load_run_photos(run_dir: Path, custom: str) -> list[dict]:
    idir = internal_dir_of(run_dir)
    extracted_dir = idir / "extracted"
    if not extracted_dir.exists():
        return []
    cached = worker._load_analysis_cache(run_dir, custom)
    reasons_map: dict[str, str] = {}
    reasons_path = idir / "reasons.json"
    if reasons_path.exists():
        try:
            for item in json.loads(reasons_path.read_text(encoding="utf-8")):
                if item.get("key") and item.get("why"):
                    reasons_map[str(item["key"])] = str(item["why"]).strip()
                elif item.get("id") is not None and item.get("why"):
                    reasons_map[f"frame{int(item['id'])}"] = str(item["why"]).strip()
        except Exception:  # noqa: BLE001
            pass

    photos: list[dict] = []
    for jpg in sorted(p for p in extracted_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS):
        ckey = worker.photo_cache_key(jpg.name)
        report = cached.get(ckey) or cached.get(jpg.name)
        if report is not None:
            mtime_ns = jpg.stat().st_mtime_ns
            thumb, phash = _load_image_and_thumb(str(jpg), mtime_ns)
            photos.append(
                {
                    "id": f"{run_dir.name}/{ckey}",
                    "name": jpg.name,
                    "path": jpg,
                    "mtime_ns": mtime_ns,
                    "image": thumb,
                    "hash": phash,
                    "report": report,
                    "why": str(report.get("why") or reasons_map.get(ckey) or "").strip(),
                }
            )
    return photos


def show_photo_details(p: dict) -> None:
    r = p["report"]
    rec_styles = list(r.get("recommended_styles") or [])
    if not rec_styles and isinstance(r.get("scores"), dict):
        style_scores = [(k, v) for k, v in r["scores"].items() if k in STYLES]
        rec_styles = [k for k, _ in sorted(style_scores, key=lambda kv: -kv[1])[:3]]
    if rec_styles:
        st.caption("**Styles:** " + " · ".join(rec_styles))
    if p.get("why"):
        st.markdown(f"**Why picked:** {p['why']}")
    with st.expander("Strengths & areas to improve"):
        if r.get("strengths"):
            st.markdown("**Strengths**" + "".join(f"\n- {x}" for x in r["strengths"]))
        if r.get("improvement_areas"):
            st.markdown("**Areas to improve**" + "".join(f"\n- {x}" for x in r["improvement_areas"]))
        if p["excluded"]:
            st.markdown("**Why left out**" + "".join(f"\n- {x}" for x in p["excluded"]))


def render_usage_bars(provider: str, api_key: str = "") -> None:
    cfg = ai_pick.PROVIDERS[provider]
    limiter = ai_pick.RateLimiter(
        state_path=usage_path_for(provider),
        safe_rpm=cfg["safe_rpm"],
        safe_tpm=cfg["safe_tpm"],
        limit_rpd=cfg["limit_rpd"],
        limit_tpd=cfg["limit_tpd"],
        model=cfg["model"],
        api_key_hash=ai_pick.key_fingerprint(api_key),
    )
    st.progress(
        min(1.0, limiter.daily_requests / max(1, cfg["limit_rpd"])),
        text=f"Daily requests: **{limiter.daily_requests} / {cfg['limit_rpd']}**",
    )
    st.progress(
        min(1.0, limiter.daily_tokens / max(1, cfg["limit_tpd"])),
        text=f"Daily tokens: **{limiter.daily_tokens:,} / {cfg['limit_tpd']:,}**",
    )
    if limiter.daily_requests > 0 and st.button(
        "Reset local counter",
        key=f"reset_usage_{provider}",
        help="Resets only this app's local counter if you switched to a brand-new API key or quota reset.",
        width="stretch",
    ):
        usage_path_for(provider).unlink(missing_ok=True)
        st.rerun()


def _render_chunk_details(run_dir: Path) -> None:
    """Collapsible UI view showing which chunks finished and which remain."""
    idir = internal_dir_of(run_dir)
    chunk_files: list[tuple[str, Path]] = []
    if (idir / "chunks.json").is_file():
        chunk_files.append(("Video", idir / "chunks.json"))
    videos_dir = idir / "videos"
    if videos_dir.exists():
        for cpath in sorted(videos_dir.glob("*/_internal/chunks.json")):
            chunk_files.append((cpath.parents[1].name, cpath))

    if not chunk_files:
        st.caption("No chunk data yet — waiting for the first video scan to finish.")
        return

    for label, cpath in chunk_files:
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        p1 = data.get("pass1_done", {})
        p2 = data.get("pass2_done", {})
        plan = data.get("plan", {})
        p1_total = max(len(p1), int(plan.get("est_p1_calls", len(p1))))
        all_sl = []
        seen = set()
        for vals in p1.values():
            for x in vals:
                if x not in seen:
                    seen.add(x)
                    all_sl.append(x)
        rb = int(plan.get("review_batch_size", 4))
        p2_total = (len(all_sl) + rb - 1) // rb if all_sl else 0

        if len(chunk_files) > 1 or data.get("video"):
            st.markdown(f"**{data.get('video', label)}**")

        p1_done_rows = [f"Part {int(k) + 1}: done ({len(v)} picked)" for k, v in sorted(p1.items(), key=lambda kv: int(kv[0]))]
        p1_left_rows = [f"Part {i + 1}: pending" for i in range(p1_total) if str(i) not in p1]
        st.markdown(f"Pass 1 ({len(p1)}/{p1_total} done): " + (" · ".join(p1_done_rows + p1_left_rows) or "—"))

        if p2_total > 0 or p2:
            p2_done_rows = [f"Group {int(k) + 1}: done ({len(v)} kept)" for k, v in sorted(p2.items(), key=lambda kv: int(kv[0]))]
            p2_left_rows = [f"Group {i + 1}: pending" for i in range(p2_total) if str(i) not in p2]
            st.markdown(f"Pass 2 ({len(p2)}/{p2_total} done): " + (" · ".join(p2_done_rows + p2_left_rows) or "—"))


def load_fallback_keys() -> dict[str, str]:
    """Build provider -> api_key map from environment/.env for automatic fallback switching."""
    out: dict[str, str] = {}
    for p_id, cfg in ai_pick.PROVIDERS.items():
        val, _ = load_dotenv_key(cfg["env_var"])
        if val:
            out[p_id] = val
    return out


@st.fragment(run_every=1)
def live_status_panel(run_dir: Path, api_key: str, provider: str, auto_switch: bool = False) -> None:
    """Auto-refreshes every 1s while a background project is running."""
    st_data = worker.read_status(run_dir)
    running = worker.is_running(run_dir)
    state = st_data.get("state", "")

    if running:
        with st.container(border=True):
            top_l, top_r = st.columns([4, 1], vertical_alignment="center")
            with top_l:
                st.markdown(f"### ⏳ {st_data.get('headline', 'Working in the background...')}")
            with top_r:
                if st.button(
                    "Pause",
                    icon=":material/pause:",
                    key=f"pause_{run_dir.name}",
                    width="stretch",
                    help="Pause safely so you can switch models and resume from the saved checkpoint.",
                ):
                    worker.pause_project(run_dir)
                    st.rerun()
            st.caption(st_data.get("detail", "You can switch to saved projects anytime — this keeps running."))
            st.progress(float(st_data.get("progress", 0.05)))
            with st.expander("View chunk details"):
                _render_chunk_details(run_dir)
    elif state in ("paused", "error", "running"):
        # Note: state=="running" with not running means Streamlit was restarted mid-job
        is_stale = state == "running"
        title_txt = "Paused (app restarted)" if is_stale else st_data.get("headline", "Paused")
        detail_txt = (
            "The app was restarted while this project was running. Completed chunks are saved — click Resume to continue, or delete this project."
            if is_stale
            else st_data.get("detail", "Completed progress is saved.")
        )
        with st.container(border=True):
            st.warning(detail_txt, title=title_txt)
            with st.expander("View chunk details"):
                _render_chunk_details(run_dir)
            if st_data.get("error"):
                with st.expander("Error details"):
                    st.code(st_data["error"])
            if st.button(
                f"Resume with {ai_pick.PROVIDERS[provider]['label'].split('(')[0].strip()}",
                type="primary",
                icon=":material/fast_forward:",
                disabled=not api_key,
                key=f"resume_{run_dir.name}",
            ):
                worker.start_project(
                    run_dir,
                    api_key,
                    provider=provider,
                    usage_path=usage_path_for(provider),
                    auto_switch=auto_switch,
                    fallback_keys=load_fallback_keys(),
                )
                st.rerun()
    elif (internal_dir_of(run_dir) / "chunks.json").is_file() or (internal_dir_of(run_dir) / "videos").exists():
        with st.expander("View chunk details"):
            _render_chunk_details(run_dir)


# --- Page config & state ---
st.set_page_config(page_title="ModelStudio AI", layout="wide")

saved_runs = list_saved_runs()
if "view" not in st.session_state:
    st.session_state["view"] = "project" if saved_runs else "new"
if "active_run_dir" not in st.session_state:
    st.session_state["active_run_dir"] = str(saved_runs[0]) if saved_runs else None

# --- Sidebar: New Project + Saved Projects + Usage ---
with st.sidebar:
    st.title("ModelStudio AI")
    if st.button("New project", type="primary" if st.session_state["view"] == "new" else "secondary", icon=":material/add:", width="stretch"):
        st.session_state["view"] = "new"
        st.session_state["selected_group_id"] = None
        st.rerun()

    st.divider()
    st.subheader("Projects")
    if saved_runs:
        for rdir in saved_runs:
            is_selected = st.session_state["view"] == "project" and st.session_state.get("active_run_dir") == str(rdir)
            if st.button(
                format_run_label(rdir),
                key=f"nav_{rdir.name}",
                type="primary" if is_selected else "secondary",
                width="stretch",
            ):
                st.session_state["view"] = "project"
                st.session_state["active_run_dir"] = str(rdir)
                st.session_state["selected_group_id"] = None
                st.rerun()
    else:
        st.caption("No projects yet.")

    st.divider()
    st.subheader("Model & API usage")
    provider = st.selectbox(
        "Choose AI model",
        options=["gemini_flash", "gemini", "groq"],
        format_func=lambda k: ai_pick.PROVIDERS[k]["label"],
        key="provider_select",
        help="If one provider hits its daily limit, switch to the other and click Resume.",
    )
    env_var = ai_pick.PROVIDERS[provider]["env_var"]
    detected_key, _ = load_dotenv_key(env_var)
    if detected_key:
        key = detected_key
        st.success(f"`{env_var}` connected")
    else:
        key = st.text_input(f"Paste {env_var}", type="password").strip()
        if provider.startswith("gemini"):
            st.caption("Tip: paste your key after `GEMINI_API_KEY=` in `C:\\vscode\\practicezone\\.env`.")
    auto_switch = st.toggle(
        "Auto-switch model on limit/error",
        value=True,
        key="auto_switch_model",
        help="Automatically switches between Gemini 3.5 Flash, Flash-Lite, and Groq if one hits a limit or API error.",
    )
    render_usage_bars(provider, key)

# --- View 1: New Project Composer ---
if st.session_state["view"] == "new":
    st.header("New project")
    st.caption(
        "Add multiple videos and/or multiple photos in one place. Large files are chunked and "
        "processed in the background — you can switch to other saved projects while it runs."
    )

    project_name = st.text_input("Project name (optional)", placeholder="e.g. rooftop_shoot")
    uploaded_files = st.file_uploader(
        "Upload multiple videos and/or photos (no 200 MB limit)",
        type=[ext.lstrip(".") for ext in VIDEO_EXTS + IMAGE_EXTS],
        accept_multiple_files=True,
    )

    local_videos = list_local_videos()
    chosen_local_videos: list[Path] = []
    if local_videos:
        chosen_local_videos = st.multiselect(
            "Or include videos already in your VS Code folder",
            options=local_videos,
            format_func=lambda p: f"{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)",
        )

    styles = st.multiselect("Optional: prefer certain styles when ranking", STYLES)
    custom = st.text_input("Custom style (optional)").strip()
    weights = {s: 50 for s in styles + (["Custom"] if custom else [])}

    has_input = bool(uploaded_files) or bool(chosen_local_videos)
    if st.button(
        "Start project in background",
        type="primary",
        icon=":material/play_arrow:",
        disabled=not (has_input and key),
        width="stretch",
    ):
        base_name = project_name.strip() or (
            uploaded_files[0].name if uploaded_files and len(uploaded_files) == 1 else (
                chosen_local_videos[0].name if chosen_local_videos and len(chosen_local_videos) == 1 else "project"
            )
        )
        run_dir = next_run_dir(base_name)
        idir = internal_dir_of(run_dir)
        source_dir = idir / "source"
        extracted_dir = idir / "extracted"
        source_dir.mkdir(parents=True, exist_ok=True)
        extracted_dir.mkdir(parents=True, exist_ok=True)

        for f in uploaded_files or []:
            dest = source_dir / f.name
            dest.write_bytes(f.getvalue())
            if dest.suffix.lower() in IMAGE_EXTS:
                (extracted_dir / f.name).write_bytes(dest.read_bytes())

        manifest = {
            "project_name": base_name,
            "local_videos": [str(p) for p in chosen_local_videos],
            "custom_style": custom,
            "weights": weights,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        (idir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        worker.start_project(
            run_dir,
            key,
            provider=provider,
            custom=custom,
            weights=weights,
            usage_path=usage_path_for(provider),
            local_videos=[str(p) for p in chosen_local_videos],
            auto_switch=auto_switch,
            fallback_keys=load_fallback_keys(),
        )
        st.session_state["view"] = "project"
        st.session_state["active_run_dir"] = str(run_dir)
        st.rerun()
    st.stop()

# --- View 2: Selected Project (live background progress + ranked gallery) ---
active_dir_str = st.session_state.get("active_run_dir")
if not active_dir_str or not Path(active_dir_str).exists():
    st.info("Click **New project** in the sidebar to start.")
    st.stop()

run_dir = Path(active_dir_str)
h_col1, h_col2, h_col3 = st.columns([3, 1.1, 0.8], vertical_alignment="bottom")
with h_col1:
    st.header(format_run_label(run_dir))
with h_col2:
    short_model = ai_pick.PROVIDERS[provider]["label"].split("(")[0].strip()
    if st.button(
        f"Re-run on {short_model}",
        icon=":material/refresh:",
        disabled=not key or worker.is_running(run_dir),
        key=f"rerun_{run_dir.name}",
        width="stretch",
        help="Creates a fresh numbered folder so you can compare old vs new results side by side.",
    ):
        videos = worker._discover_videos(run_dir)
        base = re.sub(r"^\d+_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_", "", run_dir.name)
        new_dir = next_run_dir(f"{base}_{provider}")
        new_idir = internal_dir_of(new_dir)
        (new_idir / "extracted").mkdir(parents=True, exist_ok=True)
        (new_idir / "source").mkdir(parents=True, exist_ok=True)
        old_source = internal_dir_of(run_dir) / "source"
        if old_source.exists():
            for f in old_source.iterdir():
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    (new_idir / "extracted" / f.name).write_bytes(f.read_bytes())
        manifest = {
            "project_name": f"{base}_{provider}",
            "local_videos": [str(v) for v in videos],
            "custom_style": "",
            "weights": {},
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        (new_idir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        worker.start_project(
            new_dir,
            key,
            provider=provider,
            usage_path=usage_path_for(provider),
            local_videos=[str(v) for v in videos],
            auto_switch=auto_switch,
            fallback_keys=load_fallback_keys(),
        )
        st.session_state["active_run_dir"] = str(new_dir)
        st.rerun()
with h_col3:
    with st.popover("Delete", icon=":material/delete:", width="stretch", disabled=worker.is_running(run_dir)):
        st.warning(f"Permanently delete `{run_dir.name}`?")
        if st.button("Confirm delete", type="primary", key=f"del_{run_dir.name}", width="stretch"):
            shutil.rmtree(run_dir, ignore_errors=True)
            remaining = list_saved_runs()
            if remaining:
                st.session_state["active_run_dir"] = str(remaining[0])
                st.session_state["view"] = "project"
            else:
                st.session_state["active_run_dir"] = None
                st.session_state["view"] = "new"
            st.rerun()

# Live auto-refreshing status panel for background work
live_status_panel(run_dir, key, provider, auto_switch=auto_switch)

manifest_custom = ""
manifest_path = internal_dir_of(run_dir) / "manifest.json"
if manifest_path.exists():
    try:
        manifest_custom = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("custom_style", ""))
    except Exception:  # noqa: BLE001
        pass

photos = load_run_photos(run_dir, manifest_custom)
if not photos:
    if not worker.is_running(run_dir):
        st.info("This project has no analysed photos yet.")
    st.stop()

st.divider()
threshold = st.slider(
    "Quality threshold (minimum score out of 100 — local filter only, 0 API calls)",
    0,
    100,
    70,
    help="Only changes which photos appear below. Nothing is deleted and Groq is NOT called again.",
)
kept = rank_photos(photos, {}, threshold)
left_out = [p for p in photos if p["excluded"]]

PRIORITY_STYLES = ["Confident", "Masculine", "Model-like", "Cute", "Gentleman", "Editorial", "Natural", "Cinematic"]
sort_options = ["Overall", "Technical quality", "Potential"] + PRIORITY_STYLES
sort_by = st.selectbox(
    "Sort & rank by (independent style ranking, 0 API calls)",
    options=sort_options,
    index=0,
)
if sort_by == "Technical quality":
    kept = sorted(kept, key=lambda p: -float(p["report"].get("technical_quality", p["match"])))
elif sort_by == "Potential":
    kept = sorted(kept, key=lambda p: -float(p["potential"]))
elif sort_by in PRIORITY_STYLES:
    kept = sorted(kept, key=lambda p: -float((p["report"].get("scores") or {}).get(sort_by, 0)))
for idx_r, p in enumerate(kept, 1):
    p["rank"] = idx_r

vote_map = feedback.get_vote_map()

# Save to ranked/ & report.json only when explicitly requested (never blocks slider/UI clicks!)
save_col1, save_col2 = st.columns([3, 1], vertical_alignment="bottom")
with save_col1:
    st.caption(f"Output folder: `{run_dir}` (`ranked/` + `report.json`). Internal files stay hidden in `_internal/`.")
with save_col2:
    if st.button("Save current view to folder", icon=":material/save:", key=f"save_{run_dir.name}", width="stretch"):
        with st.spinner("Saving full-resolution ranked photos..."):
            save_grouped_outputs(run_dir, photos, kept)
        st.success("Saved!", icon=":material/check_circle:")

m1, m2, m3 = st.columns(3)
m1.metric("Going further", len(kept))
m2.metric("Left out", len(left_out))
m3.metric("Top score", f"{kept[0]['match']:.0f}" if kept else "—")

st.subheader(f"Best photos — grouped & ranked")

# Stage 2: Local Pinterest Color Presets + Variable Grid / Zoom-out view
preset_col, split_col = st.columns([2, 1.4], vertical_alignment="bottom")
with preset_col:
    selected_preset = st.segmented_control(
        "Stage 2 look preset (local, 0 API cost)",
        options=presets.PRESETS,
        default="Original",
    ) or "Original"
with split_col:
    show_compare = st.toggle("Before / After", value=False, disabled=selected_preset == "Original")

grid_col, compact_col = st.columns([2, 1.4], vertical_alignment="bottom")
with grid_col:
    grid_cols = st.segmented_control(
        "Grid columns (zoom out for one screenshot)",
        options=[2, 3, 4, 6, 8],
        default=3,
    ) or 3
with compact_col:
    compact_mode = st.toggle(
        "Compact screenshot view (images only)",
        value=grid_cols >= 6,
        help="Hides text descriptions so all photos fit together on one screen.",
    )

crop_choices = st.session_state.setdefault("crop_choices", {})
groups = group_similar_photos(kept)
st.caption(
    f"**{len(groups)} distinct pose group(s)** from {len(kept)} passing photos. "
    "No auto-crop is forced — your full photo stays intact unless you pick a crop variant below."
)

selected_group_id = st.session_state.get("selected_group_id")
chosen: list[dict] = []

cols = st.columns(int(grid_cols))
for i, g in enumerate(groups):
    p = g["leader"]
    member_count = len(g["members"])
    cur_crop = crop_choices.get(p["id"], "Original (Full)")
    with cols[i % int(grid_cols)]:
        with st.container(border=True):
            styled_bytes = _apply_preview_cached(str(p["path"]), p["mtime_ns"], cur_crop, selected_preset)
            cap = f"#{p['rank']} · {p['match']:.0f} (→ {p['potential']:.0f})"
            if member_count > 1:
                cap += f" · {member_count} in group"
            if show_compare and selected_preset != "Original":
                base_bytes = _apply_preview_cached(str(p["path"]), p["mtime_ns"], cur_crop, "Original")
                b_col, a_col = st.columns(2)
                b_col.image(base_bytes, caption="Before", alt=f"Before {p['name']}", width="stretch")
                a_col.image(styled_bytes, caption=selected_preset, alt=f"After {selected_preset} {p['name']}", width="stretch")
            else:
                st.image(
                    styled_bytes,
                    caption=cap,
                    alt=f"Ranked #{p['rank']} photo with score {p['match']:.0f} and potential {p['potential']:.0f}",
                    width="stretch",
                )
            if compact_mode:
                chosen.append(p)
            else:
                if st.checkbox("Include in ZIP", value=True, key=f"export_{p['id']}"):
                    chosen.append(p)
                st.caption(f"Score **{p['match']:.0f}** · Propagated (if improved): **{p['potential']:.0f}**")
                tech_q = p["report"].get("technical_quality")
                conf = str(p["report"].get("confidence", "")).lower()
                unc_reason = str(p["report"].get("uncertainty_reason", "")).strip()
                meta_parts = []
                if tech_q is not None:
                    meta_parts.append(f"Tech **{float(tech_q):.0f}**")
                if conf in ("high", "medium", "low"):
                    meta_parts.append(f"Conf: **{conf}**" + (f" ({unc_reason})" if conf != "high" and unc_reason else ""))
                if sort_by in PRIORITY_STYLES:
                    meta_parts.append(f"{sort_by}: **{float((p['report'].get('scores') or {}).get(sort_by, 0)):.0f}**")
                if meta_parts:
                    st.caption(" · ".join(meta_parts))
                cur_vote = (vote_map.get(p["id"]) or {}).get("vote")
                vb1, vb2 = st.columns(2)
                if vb1.button(
                    "👍 Good",
                    key=f"good_{p['id']}",
                    type="primary" if cur_vote == "good" else "secondary",
                    width="stretch",
                ):
                    rec_styles = [str(s).lower() for s in (p["report"].get("recommended_styles") or [])[:3]]
                    feedback.record_vote(p["id"], "good", tags=["good_shot"], preferred_styles=rec_styles)
                    st.rerun()
                if vb2.button(
                    "👎 Bad",
                    key=f"bad_{p['id']}",
                    type="primary" if cur_vote == "bad" else "secondary",
                    width="stretch",
                ):
                    feedback.record_vote(p["id"], "bad", tags=["weak_shot"])
                    st.rerun()
                btn_label = f"Open group ({member_count} similar) & crop ideas" if member_count > 1 else "Crop variants & details"
                if st.button(btn_label, key=f"grp_{g['id']}", width="stretch"):
                    st.session_state["selected_group_id"] = None if selected_group_id == g["id"] else g["id"]
                    st.rerun()
                show_photo_details(p)

# --- Inline Group + Crop Variant Drawer (opens right here, NOT a popup) ---
active_group = next((g for g in groups if g["id"] == st.session_state.get("selected_group_id")), None)
if active_group is not None:
    st.divider()
    with st.container(border=True):
        head_l, head_r = st.columns([4, 1], vertical_alignment="center")
        with head_l:
            st.subheader(f"Group #{active_group['leader']['rank']} — {len(active_group['members'])} similar photo(s)")
        with head_r:
            if st.button("Close", icon=":material/close:", key="close_group_panel", width="stretch"):
                st.session_state["selected_group_id"] = None
                st.rerun()

        m_cols = st.columns(min(4, max(1, len(active_group["members"]))))
        for idx_m, m in enumerate(active_group["members"]):
            with m_cols[idx_m % len(m_cols)]:
                with st.container(border=True):
                    suggested = list(m["report"].get("crop_suggestions") or [])
                    cur_v = crop_choices.get(m["id"], "Original (Full)")
                    preview_bytes = _apply_preview_cached(str(m["path"]), m["mtime_ns"], cur_v, selected_preset)
                    st.image(
                        preview_bytes,
                        caption=f"Score {m['match']:.0f} → Potential {m['potential']:.0f}",
                        alt=f"Group member {m['name']}",
                        width="stretch",
                    )
                    new_v = st.selectbox(
                        "Crop variant (you decide)",
                        options=CROP_VARIANTS,
                        index=CROP_VARIANTS.index(cur_v) if cur_v in CROP_VARIANTS else 0,
                        key=f"crop_{m['id']}",
                        help=("AI suggested: " + ", ".join(suggested)) if suggested else "Head-safe crop options.",
                    )
                    if new_v != cur_v:
                        crop_choices[m["id"]] = new_v
                        st.rerun()
                    if suggested:
                        st.caption("Suggested: " + " · ".join(suggested))
                    if m["report"].get("improvement_areas"):
                        st.caption("Improve: " + "; ".join(m["report"]["improvement_areas"][:2]))

if left_out:
    with st.expander(f"Left out ({len(left_out)})"):
        lo_cols = st.columns(4)
        for i, p in enumerate(left_out):
            with lo_cols[i % 4]:
                with st.container(border=True):
                    st.image(p["image"], caption=p["name"], alt=f"Left out photo {p['name']}", width="stretch")
                    show_photo_details(p)

# Lazy ZIP creation — never slows down sliders or button clicks
zip_key = f"zip_{run_dir.name}_{selected_preset}_{len(chosen)}"
if st.button(f"Prepare ZIP download ({len(chosen)} photos · {selected_preset})", icon=":material/folder_zip:", key=f"prep_{zip_key}"):
    with st.spinner("Building full-resolution ZIP..."):
        st.session_state["ready_zip_key"] = zip_key
        st.session_state["ready_zip_bytes"] = build_zip(kept + left_out, chosen, preset=selected_preset)
if st.session_state.get("ready_zip_key") == zip_key and st.session_state.get("ready_zip_bytes"):
    st.download_button(
        f"Download ZIP ({selected_preset})",
        st.session_state["ready_zip_bytes"],
        file_name=f"{run_dir.name}_modelstudio.zip",
        mime="application/zip",
        icon=":material/download:",
        type="primary",
    )
