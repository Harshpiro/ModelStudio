# ModelStudio AI

**Local AI-powered aesthetic photo curator** that turns posing videos or large photo batches into **ranked, diverse, Pinterest- and Instagram-worthy selections** — with a dark editorial web UI, feedback-driven taste memory, live activity logs, non-destructive color presets, and safe ZIP export.

> Unlike basic sharpness/blur detectors, ModelStudio evaluates **visual appeal, mood, pose aesthetics, expression, composition, and cinematic atmosphere** separately from objective technical quality.

---

## Table of Contents

- [What It Is Used For](#what-it-is-used-for)
- [Core Capabilities & Use Cases](#core-capabilities--use-cases)
- [System Architecture](#system-architecture)
- [End-to-End Pipeline Flow](#end-to-end-pipeline-flow)
- [Step-by-Step Functioning](#step-by-step-functioning)
- [Project Structure](#project-structure)
- [Multi-Provider Rate Limiting & Checkpointing](#multi-provider-rate-limiting--checkpointing)
- [Feedback & Taste Memory Loop](#feedback--taste-memory-loop)
- [REST API Reference](#rest-api-reference)
- [Quick Start](#quick-start)
- [Configuration & Tips](#configuration--tips)

---

## What It Is Used For

When you record a posing video or shoot 100+ photos, manually scrubbing through frames to pick the 10 best Instagram/Pinterest shots is slow and inconsistent.

**ModelStudio AI** automates the curation workflow locally on your machine:

1. **Extracts & filters** candidate frames from videos (or accepts uploaded photo batches directly).
2. **Eliminates** near-identical bursts, duplicates, and accidental blinks locally (zero API cost).
3. **Evaluates** remaining photos using vision AI (`Gemini` or `Groq`) as an aesthetic editorial curator.
4. **Ranks** shots using **quality-first, diversity-aware selection** so your gallery doesn't repeat the same pose.
5. **Presents** results in a dark SPA with **Gallery**, **Review**, and **Feedback** tabs, local presets, head-safe crops, and ZIP export.

---

## Core Capabilities & Use Cases

| Use Case | How ModelStudio Handles It |
| --- | --- |
| **Posing video → IG/Pinterest picks** | FFmpeg/OpenCV sampling → motion/pHash/blink filtering → contact-sheet AI picking → ranked gallery. |
| **Large photo shoot (100+ photos)** | Direct upload skips Step 1 video decoding, pads mixed aspect ratios onto uniform contact sheets, deduplicates bursts, and scores in parallel batches. |
| **Multi-video shoot** | Discovers all videos in a run, processes up to 2 videos concurrently on Gemini (sequential on Groq), and merges rankings. |
| **Moody / cinematic night shoots** | Prompts explicitly avoid penalizing tasteful dark or cinematic lighting, ranking by aesthetic appeal instead of brightness alone. |
| **Avoiding repeated poses** | Multi-signal similarity (`dHash` + 3×3 RGB/luminance composition grid + aspect ratio) with greedy MMR-style `diversity_rank()`. |
| **Teaching your personal taste** | 👍 / 👎 votes with specific tags (`confident_vibe`, `strong_posture`, `open_mouth`, `awkward_hands`) are distilled into an outfit-agnostic prompt hint injected into future runs. |
| **Previewing looks before export** | Local zero-API-cost presets (`Original`, `Moody Editorial`, `Warm Film`, `Clean Natural`, `B&W Grain`) + head-safe crop variants (`4:5 Head-Safe Top`, `4:5 Centered`, `1:1 Portrait Square`, `Upper-Body Tight`). |
| **Safe offline archiving** | In-memory ZIP export with `Originals/`, `Crop_Variants/`, `Reports/photo_scores.json`, and `manifest.json`. |

---

## System Architecture

```mermaid
flowchart TB
    UI["Web SPA (web/index.html)<br/>Gallery · Review · Feedback · Usage"]
    API["FastAPI Backend (server.py)<br/>REST API · Caching · Auto-reload"]
    WK["Background Worker (worker.py)<br/>Threads · Pause/Resume · Checkpoints · Activity Log"]
    PICK["Vision & Sampling Engine (ai_pick.py)<br/>FFmpeg/OpenCV · MediaPipe · Contact Sheets · RateLimiter"]
    INT["Intelligence Layer (intelligence/)<br/>scoring · confidence · preferences · similarity/diversity"]
    FB["Feedback Store (feedback/)<br/>feedback.py · feedback.json"]
    ED["Editing Layer (editing/)<br/>presets.py · variants.py · edit_pipeline.py"]
    EX["Export Engine (export/zip_export.py)<br/>Safe in-memory ZIP builder"]
    OUT["Local Runs (output/)<br/>ranked/ · _internal/ · report.json · activity.log"]
    PROV["Vision APIs<br/>Gemini 3.5 Flash-Lite · Gemini 3.5 Flash · Groq Qwen 3.8 27B"]

    UI <--> API
    API --> WK
    API --> ED
    API --> EX
    API --> FB
    API --> INT
    API --> OUT
    WK --> PICK
    WK --> INT
    WK --> OUT
    PICK --> PROV
    WK --> PROV
    INT --> FB
    EX --> ED
```

---

## End-to-End Pipeline Flow

```mermaid
flowchart LR
    A["Input<br/>Videos or Photos"] --> B["Step 1: Local Sampling<br/>FFmpeg + diff + pHash + Blink"]
    B --> C["Pass 1: Contact Sheets<br/>Vision AI picks standout IDs"]
    C --> D{"Provider?"}
    D -- "Groq" --> E["Pass 2: Close Review<br/>Groups of 4"]
    D -- "Gemini (fast path)" --> F["Pre-Step-3 Dedup<br/>dHash <= 4/64 · keep sharpest"]
    E --> F
    F --> G["Step 3: Batched Scoring<br/>Parallel Gemini (up to 3×12)<br/>or Groq (1×2)"]
    G --> H["Diversity Ranking<br/>65% Aesthetic + 35% Overall<br/>dHash + 3×3 Comp + Aspect"]
    H --> I["Outputs<br/>ranked/ · strong alternates<br/>_internal/left_out/ · report.json"]
```

---

## Step-by-Step Functioning

### Step 1 — Video Decoding & Local Filtering (`ai_pick.py`)
- Selects a sampling profile (`fast`, `balanced`, or `thorough`) and contact-sheet grid based on video duration and active AI provider.
- Decodes frames with **FFmpeg** (5–10× faster than OpenCV on 4K video; automatic OpenCV fallback if FFmpeg is not on `PATH`).
- Filters in **cheap-to-expensive order** for speed:
  1. Frame motion difference (`min_diff`)
  2. 64-bit perceptual hash (`pHash`) duplicate removal
  3. MediaPipe `face_landmarker.task` blink detection (`EAR < 0.16`)
- Logs every stage (`Decoding...`, `decoded N frames`, `kept X/N`, `skipped dup/blink`) to `_internal/activity.log`.

### Step 2 — Contact-Sheet Vision Selection (`ai_pick.py`)
- Packs frames onto uniform, aspect-ratio-safe JPEG contact sheets with yellow frame IDs (drastically cutting API requests).
- **Gemini:** 48 frames/sheet, up to 3 parallel workers, skips Pass 2 to go straight to batched scoring.
- **Groq:** 12–16 frames/sheet, 1 sequential worker (respects 8K TPM cap), followed by Pass 2 close review in groups of 4.
- Uses aesthetic curator prompts (`BRIEF`) + your distilled outfit-agnostic taste preferences.

### Step 3 — Pre-Scoring Deduplication & Parallel Aesthetic Scoring (`worker.py`)
- **Pre-Step-3 deduplication:** removes near-identical bursts (`dHash` Hamming distance ≤ `4/64`), keeping the sharpest frame by Laplacian variance so you don't waste API quota on duplicates.
- **Batched scoring:** sends up to **12 photos/call on Gemini** (up to 3 parallel workers) or **2 photos/call on Groq** (1 worker).
- Returns separated, backward-compatible dimensions:
  - `aesthetic_appeal` & `aesthetic_category` (10 aesthetics including *Pinterest lifestyle*, *Cinematic night*, *Moody editorial*, *Street-style fashion*, *Relaxed gentleman*, etc.)
  - `overall_score`, `potential_score`, `expression_score`, `posture_score`, `composition_score`
  - Objective `technical_quality` (kept strictly separate from personal taste)
  - `confidence`, `uncertainty_reason`, `why`, `strengths`, `improvement_areas`, `crop_suggestions`, `recommended_styles`, `rejection_reasons`
- Checkpoints every completed batch immediately into `_internal/analysis_cache.json`.

### Step 4 — Quality-First, Diversity-Aware Ranking (`intelligence/similarity_engine.py`, `worker.py`)
- Ranks qualifying shots using **65% `aesthetic_appeal` + 35% `overall_score`** (or your custom style weights).
- Uses `photo_fingerprint()` (**dHash + 3×3 spatial RGB composition grid + aspect ratio**) and greedy MMR-style `diversity_rank()`:
  - Prevents repeated near-identical poses in the top gallery.
  - Never lets a mediocre shot outrank a much stronger one.
- Preserves borderline high-potential shots (`threshold - 10`..`threshold`) as `"alternate"` entries in `report.json`.
- Writes ranked full-resolution JPEGs to `ranked/`, excluded/duplicate frames to `_internal/left_out/`, and logs the snapshot summary.

### Step 5 — Review, Feedback, Editing & Export (`web/index.html`, `editing/`, `export/`)
- **Gallery tab:** fast cached browsing (persistent `dhash_cache.json` + thumbnail `_IMG_CACHE`), threshold slider, sort by `Overall` / `Aesthetic appeal` / `Technical quality` / `Expression` / `Posture` / `Composition` / `Potential` / style, grid density, hover crop preview, Before/After toggle, and **Export** checkboxes.
- **Review tab:** full-size photo view with *Why it's ranked #N*, aesthetic category, dimension score cards, strengths, areas of improvement, Prev/Next navigation, and quick vote buttons.
- **Feedback tab:** vote totals, distilled *Liked* / *Avoid* / *Style* patterns, and per-photo vote editor.
- **Export ZIP:** builds a safe in-memory ZIP containing originals, cropped/preset variants, JSON reports, and `manifest.json`.

---

## Project Structure

```text
ModelStudio/
├── server.py               # FastAPI backend, API routes, dHash & thumbnail caches, auto-reload
├── worker.py               # Background worker, parallel Step 3, pre-dedup, pause/resume, activity.log
├── ai_pick.py              # FFmpeg/OpenCV sampling, blink filter, contact sheets, RateLimiter
├── app.py                  # Legacy Streamlit UI
├── intelligence/           # Central photo intelligence layer
│   ├── photo_intelligence.py   # normalize_report() facade
│   ├── aesthetic_scoring.py    # Independent dimension/style sorting
│   ├── confidence_engine.py    # Confidence & uncertainty normalization
│   ├── preference_engine.py    # Prompt preference hint builder
│   └── similarity_engine.py    # dHash + 3x3 composition + aspect diversity_rank()
├── feedback/               # In-context taste memory
│   ├── feedback.py             # Storage, vote summary, outfit-agnostic prompt hint
│   └── feedback.json           # Local votes (gitignored)
├── editing/                # Local non-destructive editing (0 API cost)
│   ├── presets.py              # Original, Moody Editorial, Warm Film, Clean Natural, B&W Grain
│   ├── variants.py             # Head-safe crop variants
│   └── edit_pipeline.py        # User-approved edit contract
├── export/                 # Safe export builder
│   └── zip_export.py           # In-memory ZIP with manifest & reports
├── web/
│   └── index.html              # Dark editorial SPA (Gallery / Review / Feedback / Usage)
├── _models/                # Local MediaPipe face_landmarker.task (gitignored)
└── output/                 # Numbered project runs, caches, usage JSONs & logs (gitignored)
```

---

## Multi-Provider Rate Limiting & Checkpointing

| Provider ID | Model | Safe RPM | Safe TPM | Default RPD | Batch / Sheet Strategy |
| --- | --- | ---: | ---: | ---: | --- |
| `gemini` | `gemini-3.5-flash-lite` | 12 | 250,000 | 1,000 | 48/sheet · 3 parallel · skips Pass 2 · 12/score call |
| `gemini_flash` | `gemini-3.5-flash` | 5 | 250,000 | 20 | 48/sheet · 3 parallel · skips Pass 2 · 12/score call |
| `groq` | `qwen/qwen3.8-27b` | 9 | 7,000 | 100 | 12–16/sheet · 1 sequential · Pass 2 · 2/score call |

- Thread-safe sliding-window `RateLimiter` prevents parallel workers from bursting past RPM/TPM limits.
- Per-key daily usage is persisted in `output/<provider>_usage.json`.
- Auto-switch falls back to the next keyed provider if a daily limit or API error occurs (while logging the exact error).
- Every Pass 1 chunk (`chunks.json`) and Step 3 batch (`analysis_cache.json`) is checkpointed for safe **Pause → Resume**.

---

## Feedback & Taste Memory Loop

```mermaid
flowchart LR
    V["User Vote (👍 / 👎 / Mismatch)<br/>+ Tags & Note"] --> DB["feedback/feedback.json"]
    DB --> S["build_summary()<br/>Top 6 Liked & Top 6 Avoid tags"]
    S --> H["format_prompt_hint()<br/>Outfit-agnostic cue block"]
    H --> P1["Pass 1 Contact-Sheet Selection<br/>(ai_pick.py)"]
    H --> P2["Pass 2 Review Sheet<br/>(ai_pick.py)"]
    H --> P3["Step 3 Scoring & Critique<br/>(worker.py)"]
```

- **In-context preference learning** (no fine-tuning required — takes effect on the very next run).
- **Outfit-agnostic by design:** style preferences are stored for UI context only, so feedback from one shoot doesn't overfit future outfits or locations.
- Objective `technical_quality` stays isolated from personal preferences.

---

## REST API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serve the web SPA (`web/index.html`) |
| `GET` | `/api/meta` | Presets, styles, crop variants, tags, providers, sampling profiles, feedback summary |
| `GET` | `/api/runs` | List all numbered runs with status summary |
| `GET` | `/api/runs/{run_name}` | Full run data: summary, normalized photos (cached dHash), groups, activity logs |
| `GET` | `/api/runs/{run_name}/logs` | Standalone activity log reader |
| `POST` | `/api/runs/new` | Create & start a new run (multipart: files, local videos, provider, profile, custom style) |
| `POST` | `/api/runs/{run_name}/pause` | Signal graceful pause for a running job |
| `POST` | `/api/runs/{run_name}/resume` | Resume a paused/errored run from saved checkpoints |
| `POST` | `/api/runs/{run_name}/rerun` | Re-run a project on another model/profile (reuses videos, source images, or extracted frames) |
| `POST` | `/api/runs/{run_name}/export` | Download a safe ZIP export with selected photos, crops, preset & reports |
| `DELETE` | `/api/runs/{run_name}` | Delete a project (waits briefly if pausing, clears read-only locks & caches) |
| `GET` | `/api/image/{run_name}/{filename}` | Cached thumbnail/preview with optional `preset` and `max_size` |
| `POST` | `/api/feedback` | Save or update a vote with tags, styles & note |
| `DELETE` | `/api/feedback/{photo_id}` | Undo a vote |
| `GET` | `/api/usage` | Provider quota/usage dashboard data |
| `GET` | `/api/local-videos` | Discover local videos in the workspace |

---

## Quick Start

### 1. Install dependencies
```powershell
cd C:\vscode\ModelStudio
pip install -r requirements.txt
```
*(Recommended: ensure `ffmpeg` is installed and on `PATH` for 5–10× faster video decoding.)*

### 2. Configure API keys
Create `.env` in `C:\vscode\ModelStudio` (also auto-checked in `..\.env` and `..\practicezone\.env`):
```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

### 3. Run the studio
```powershell
python server.py
```
Open **`http://127.0.0.1:8000`**.

---

## Configuration & Tips

- **Auto-reload:** Enabled by default (`MODELSTUDIO_RELOAD=1`). Set `MODELSTUDIO_RELOAD=0` before running `python server.py` to disable reload during long jobs.
- **Custom daily limits:** Override RPD limits via `GEMINI_FLASH_RPD`, `GEMINI_RPD`, or `GROQ_RPD`.
- **Sampling profiles:**
  - `fast` (`0.65×` FPS, `min_diff=2.5`) — quick preview, fewest API calls.
  - `balanced` (`1.0×` FPS, `min_diff=1.5`) — default balance of speed and coverage.
  - `thorough` (`1.35×` FPS, `min_diff=1.0`) — captures more subtle pose variations.
- **Fast studio switching:** Photo `dHash` fingerprints are cached per run in `_internal/dhash_cache.json` and thumbnails are cached in memory (`_IMG_CACHE`).
