"""Automatic rate-limit-aware, chunked Groq vision picker for ModelStudio AI.

Target model limits (qwen/qwen3.8-27b):
  - 10 requests / minute  (RPM)
  - 100 requests / day    (RPD)
  - 8,000 tokens / minute (TPM)   <-- real bottleneck
  - 200,000 tokens / day  (TPD)

How it avoids rate limits automatically (no manual chunk tuning):
- Automatically chooses sample_fps and contact-sheet grid size from the video duration
  so the whole run stays comfortably inside daily limits (100 RPD / 200K TPD).
- Packs up to 12 frames (or 16 for long videos) into a single JPEG contact sheet,
  because Groq counts ~2,048 tokens per image regardless of grid size.
- Tracks actual tokens returned by Groq (`usage.total_tokens`) in a sliding 60-second
  window and automatically waits before sending the next call if TPM/RPM would be hit.
- Saves returned photos and updates ranking in out_dir immediately after each chunk.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

try:
    from intelligence import build_prompt_preferences as _build_prompt_prefs
except Exception:  # noqa: BLE001
    _build_prompt_prefs = None

MODEL = "qwen/qwen3.8-27b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FLASH_MODEL = "gemini-3.5-flash"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "output"

PROVIDERS = {
    "gemini_flash": {
        "label": "Gemini 3.5 Flash (Best free tier · 20 RPD)",
        "model": GEMINI_FLASH_MODEL,
        "env_var": "GEMINI_API_KEY",
        "safe_rpm": 5,
        "safe_tpm": 250_000,
        "limit_rpd": 20,
        "limit_tpd": 1_000_000,
    },
    "gemini": {
        "label": "Gemini 3.5 Flash-Lite (Fast free tier)",
        "model": GEMINI_MODEL,
        "env_var": "GEMINI_API_KEY",
        "safe_rpm": 12,
        "safe_tpm": 250_000,
        "limit_rpd": 1000,
        "limit_tpd": 1_000_000,
    },
    "groq": {
        "label": "Groq · Qwen 3.8 27B (Backup)",
        "model": MODEL,
        "env_var": "GROQ_API_KEY",
        "safe_rpm": 9,
        "safe_tpm": 7_000,
        "limit_rpd": 100,
        "limit_tpd": 200_000,
    },
}

# Exact limits for qwen/qwen3.8-27b (from user's Groq dashboard)
LIMIT_RPM = 10
LIMIT_RPD = 100
LIMIT_TPM = 8_000
LIMIT_TPD = 200_000

# Safety headroom so we never trip a 429 in normal operation
SAFE_RPM = 9
SAFE_TPM = 7_000
IMAGE_TOKENS_EST = 2_048


class GeminiClient:
    """Minimal Google AI Studio REST client (uses already-installed `requests`)."""

    def __init__(self, api_key: str, model: str = GEMINI_MODEL):
        self.api_key = api_key.strip()
        self.model = model
        self.provider = "gemini"

    def generate(self, image: bytes, prompt: str, max_completion_tokens: int = 800) -> tuple[str, int]:
        import requests

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: dict = {"maxOutputTokens": max(1024, int(max_completion_tokens))}
        if "flash-lite" not in self.model.lower():
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(image).decode(),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json=payload,
            timeout=90,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {str(data)[:300]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts)
        usage = data.get("usageMetadata") or {}
        total_tok = int(usage.get("totalTokenCount", 0) or 0)
        return text, total_tok


def make_client(provider: str, api_key: str):
    """Create either a GeminiClient (Flash or Flash-Lite) or a Groq client."""
    if provider == "gemini_flash":
        return GeminiClient(api_key, model=GEMINI_FLASH_MODEL)
    if provider == "gemini":
        return GeminiClient(api_key, model=GEMINI_MODEL)
    from groq import Groq
    return Groq(api_key=api_key, max_retries=1)

BRIEF = (
    "You are an AI aesthetic photo curator selecting the most visually appealing, Pinterest-worthy, "
    "Instagram-worthy, and effortlessly cool frames from a posing shoot — NOT a technical sharpness detector "
    "or conventional headshot evaluator. "
    "Do NOT automatically favor brighter photos, centered framing, clean backgrounds, sharper focus, "
    "or direct eye contact. A slightly underexposed or moody/cinematic photo or candid side-profile with "
    "great atmosphere, personality, and style can be FAR stronger than a sharp, well-lit, boring shot. "
    "Recognize diverse aesthetics: Pinterest lifestyle, cinematic night, moody editorial, candid, minimalist, "
    "street-style fashion, vintage film, warm nostalgic, dramatic shadow, and relaxed gentleman. "
    "Compare frames against each other and pick the most memorable ones on: "
    "(A) Visual appeal & vibe — immediately draws the eye, belongs on a Pinterest board or IG carousel; "
    "(B) Pose & body language — effortless, relaxed, stylish, unconventional or confident; "
    "(C) Expression & personality — interesting, natural, candid or expressive mood (avoid awkward/open mouth, "
    "mid-motion grimace, or accidental closed eyes); "
    "(D) Composition & framing — interesting angles, negative space, outfit silhouette, subject-background interaction; "
    "(E) Lighting, color & mood — appealing shadows/highlights, tonal harmony, cinematic atmosphere. "
    "Only skip truly unusable shots (severe blur ruining the mood, awkward eyes/mouth, distorted hands). "
    "Skip near-duplicate frames of the SAME visual moment — keep only the single best-looking frame from each "
    "distinct moment. Keep 0 if none are genuinely appealing, or keep ALL distinct standout frames. "
)


class RateLimitDailyError(RuntimeError):
    """Raised when Groq reports a daily token/request limit."""


class PausedByUserError(RuntimeError):
    """Raised when the user clicks Pause mid-run."""


def _check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise PausedByUserError("Paused by user.")


def key_fingerprint(api_key: str) -> str:
    """Short non-reversible hash of an API key so switching keys resets local usage tracking."""
    k = (api_key or "").strip()
    return hashlib.sha256(k.encode("utf-8")).hexdigest()[:12] if k else ""


class RateLimiter:
    """Sliding-window RPM/TPM pacer + persisted daily RPD/TPD tracker scoped per API key."""

    def __init__(
        self,
        state_path: Path | None = None,
        safe_rpm: int = SAFE_RPM,
        safe_tpm: int = SAFE_TPM,
        limit_rpd: int = LIMIT_RPD,
        limit_tpd: int = LIMIT_TPD,
        model: str = MODEL,
        api_key_hash: str = "",
    ):
        self.safe_rpm = safe_rpm
        self.safe_tpm = safe_tpm
        self.limit_rpd = limit_rpd
        self.limit_tpd = limit_tpd
        self.model = model
        self.api_key_hash = api_key_hash
        self._lock = threading.Lock()
        self.window: deque[tuple[float, int]] = deque()  # (monotonic_ts, tokens)
        self.state_path = state_path
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.daily_requests = 0
        self.daily_tokens = 0
        if state_path and state_path.exists():
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                same_day = data.get("date") == self.today
                same_key = (not self.api_key_hash) or (data.get("key_hash", "") == self.api_key_hash)
                if same_day and same_key:
                    self.daily_requests = int(data.get("requests", 0))
                    self.daily_tokens = int(data.get("tokens", 0))
            except Exception:  # noqa: BLE001
                pass

    def _prune(self, now: float) -> None:
        cutoff = now - 62.0
        while self.window and self.window[0][0] < cutoff:
            self.window.popleft()

    def _persist(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(
                {
                    "date": self.today,
                    "model": self.model,
                    "key_hash": self.api_key_hash,
                    "requests": self.daily_requests,
                    "tokens": self.daily_tokens,
                    "limit_rpd": self.limit_rpd,
                    "limit_tpd": self.limit_tpd,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def estimate_wait(self, est_tokens: int) -> float:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            used_tokens = sum(t for _, t in self.window)
            used_reqs = len(self.window)
            if used_reqs < self.safe_rpm and used_tokens + est_tokens <= self.safe_tpm:
                return 0.0
            # Find earliest time when enough old entries expire
            need_free = (used_tokens + est_tokens) - self.safe_tpm
            freed = 0
            wait = 0.0
            for ts, tok in self.window:
                freed += tok
                wait = max(wait, (ts + 62.0) - now)
                used_reqs -= 1
                if used_reqs < self.safe_rpm and freed >= need_free:
                    break
            return max(1.0, wait)

    def wait_for_slot(
        self,
        est_tokens: int,
        on_wait: Callable[[float, str], None] | None = None,
    ) -> None:
        with self._lock:
            daily_reqs = self.daily_requests
            daily_toks = self.daily_tokens
        if daily_reqs >= self.limit_rpd:
            raise RateLimitDailyError(
                f"Daily request limit reached ({daily_reqs}/{self.limit_rpd} RPD) for {self.model}. "
                "Switch to the other provider in the sidebar and click Resume remaining work."
            )
        if daily_toks + est_tokens > self.limit_tpd:
            raise RateLimitDailyError(
                f"Daily token limit nearly reached ({daily_toks:,}/{self.limit_tpd:,} TPD) for {self.model}. "
                "Switch to the other provider in the sidebar and click Resume remaining work."
            )
        wait = self.estimate_wait(est_tokens)
        if wait > 0:
            _sleep_with_countdown(wait, f"Pacing for {self.model} rate limit", on_wait=on_wait)

    def record(self, actual_tokens: int) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            tokens = max(1, int(actual_tokens))
            self.window.append((now, tokens))
            self.daily_requests += 1
            self.daily_tokens += tokens
            self._persist()


SAMPLING_PROFILES = {
    "fast": {"label": "Fast (fewer API calls)", "fps_mult": 0.65, "min_diff": 2.5},
    "balanced": {"label": "Balanced (default)", "fps_mult": 1.0, "min_diff": 1.5},
    "thorough": {"label": "Thorough (more poses)", "fps_mult": 1.35, "min_diff": 1.0},
}


def auto_chunk_plan(duration_sec: float, provider: str = "groq", profile: str = "balanced") -> dict:
    """Automatically choose sampling FPS and contact-sheet grid size for the active provider."""
    d = max(1.0, float(duration_sec))
    is_gemini = str(provider).startswith("gemini")
    prof_key = profile if profile in SAMPLING_PROFILES else "balanced"
    prof = SAMPLING_PROFILES[prof_key]

    if is_gemini:
        # Gemini free tier has a VERY LOW RPD (~20 req/day) but VERY HIGH TPM:
        # pack as many frames as possible into each sheet to minimize total API requests.
        if d <= 90:
            sample_fps, chunk_size, cols, review_batch = 1.5, 48, 8, 16
        elif d <= 240:
            sample_fps, chunk_size, cols, review_batch = 1.0, 48, 8, 16
        else:
            sample_fps, chunk_size, cols, review_batch = max(0.25, 240.0 / d), 48, 8, 16
    else:
        # Groq Qwen 3.8 27B: tight 8K TPM cap -> compact sheets
        if d <= 60:
            sample_fps, chunk_size, cols, review_batch = 2.0, 12, 4, 4
        elif d <= 150:
            sample_fps, chunk_size, cols, review_batch = 1.5, 12, 4, 4
        elif d <= 300:
            sample_fps, chunk_size, cols, review_batch = 1.0, 16, 4, 4
        else:
            sample_fps, chunk_size, cols, review_batch = max(0.3, 240.0 / d), 16, 4, 4

    sample_fps = max(0.2, sample_fps * prof["fps_mult"])
    est_frames = max(1, int(round(d * sample_fps)))
    est_p1_calls = max(1, (est_frames + chunk_size - 1) // chunk_size)
    return {
        "provider": provider,
        "profile": prof_key,
        "min_diff": prof["min_diff"],
        "duration_sec": round(d, 1),
        "sample_fps": round(sample_fps, 2),
        "chunk_size": chunk_size,
        "sheet_cols": cols,
        "review_batch_size": review_batch,
        "est_frames": est_frames,
        "est_p1_calls": est_p1_calls,
    }


def read_frame(cap: cv2.VideoCapture, n: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
    ok, frame = cap.read()
    return frame if ok else None


def tile(frame, n: int, width: int):
    h = max(1, int(width * frame.shape[0] / frame.shape[1]))
    t = cv2.resize(frame, (width, h))
    cv2.putText(t, str(n), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return t


def _frame_diff(a, b) -> float:
    ga = cv2.cvtColor(cv2.resize(a, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(cv2.resize(b, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean(np.abs(ga - gb)))


def _sleep_with_countdown(
    seconds: float,
    prefix: str,
    on_wait: Callable[[float, str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    """Sleep in 1-second ticks so the UI countdown updates smoothly like a clock."""
    end_ts = time.monotonic() + max(0.0, float(seconds))
    while True:
        _check_stop(stop_event)
        remaining = int(round(end_ts - time.monotonic()))
        if remaining <= 0:
            break
        if on_wait:
            on_wait(remaining, f"{prefix} — {remaining}s left")
        time.sleep(min(1.0, max(0.1, end_ts - time.monotonic())))


def _is_daily_limit(err: Exception) -> bool:
    msg = str(err).lower()
    return any(k in msg for k in ("tokens per day", "requests per day", "tpd", "rpd"))


def _retry_after_seconds(err: Exception, fallback: float) -> float:
    msg = str(err)
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)?", msg, re.I)
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            return max(1.0, val / 1000.0)
        if unit == "m":
            return val * 60.0 + 1.0
        return val + 1.0
    return fallback


def chat(
    client,
    image: bytes,
    prompt: str,
    max_completion_tokens: int = 800,
    limiter: RateLimiter | None = None,
    on_wait: Callable[[float, str], None] | None = None,
    max_retries: int = 6,
) -> str:
    """Send one JPEG + prompt to Gemini or Groq with automatic rate-limit pacing."""
    is_gemini = isinstance(client, GeminiClient)
    est_tokens = IMAGE_TOKENS_EST + max(100, len(prompt) // 4) + min(max_completion_tokens, 500)
    url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    last_err: Exception | None = None

    for attempt in range(max_retries):
        _check_stop(getattr(client, "_stop_event", None))
        if limiter is not None:
            limiter.wait_for_slot(est_tokens, on_wait=on_wait)
        try:
            if is_gemini:
                text, actual = client.generate(image, prompt, max_completion_tokens=max_completion_tokens)
                if limiter is not None:
                    limiter.record(actual if actual > 0 else est_tokens)
                return text
            reply = client.chat.completions.create(
                model=MODEL,
                max_completion_tokens=max_completion_tokens,
                reasoning_effort="none",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
            )
            usage = getattr(reply, "usage", None)
            actual = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
            if limiter is not None:
                limiter.record(actual if actual > 0 else est_tokens)
            return reply.choices[0].message.content or ""
        except Exception as err:  # noqa: BLE001
            last_err = err
            msg = str(err).lower()
            if _is_daily_limit(err) or "quota" in msg and "per day" in msg:
                raise RateLimitDailyError(
                    "Daily limit reached on the active provider. "
                    "Your progress is saved — switch provider in the sidebar and click Resume.\n"
                    f"Details: {err}"
                ) from err
            if "429" in msg or "rate" in msg or "limit" in msg:
                wait = _retry_after_seconds(err, min(65.0, 12.0 * (attempt + 1)))
                if limiter is not None:
                    limiter.record(est_tokens)
                label = "Gemini" if is_gemini else "Groq"
                if on_wait:
                    on_wait(wait, f"{label} rate limit hit — auto-waiting {int(round(wait))}s then retrying...")
                time.sleep(wait)
                continue
            if any(k in msg for k in ("503", "unavailable", "overloaded", "high demand")):
                wait = min(30.0, 5.0 * (attempt + 1))
                if on_wait:
                    on_wait(wait, f"Gemini server busy (503) — waiting {int(round(wait))}s then retrying...")
                time.sleep(wait)
                continue
            if any(k in msg for k in ("connection", "timeout", "timed out", "reset", "502", "504", "network")):
                wait = min(30.0, 5.0 * (attempt + 1))
                if on_wait:
                    on_wait(wait, f"Network slow/interrupted — waiting {int(round(wait))}s then retrying...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Groq request failed after {max_retries} retries: {last_err}")


def _extract_json(text: str, expect_list: bool = True):
    cleaned = re.sub(r"```(?:json)?\s*", "", text, flags=re.I).replace("```", "").strip()
    pattern = r"\[.*\]" if expect_list else r"\{.*\}"
    found = re.search(pattern, cleaned, re.S)
    if not found:
        raise ValueError(f"The model did not return valid JSON:\n{text[:400]}")
    return json.loads(found.group())


def _safe_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        m = re.search(r"\d+", value)
        if m:
            return int(m.group())
    return None


def _make_sheet(tiles: list, per_row: int) -> bytes:
    if not tiles:
        raise ValueError("Cannot create contact sheet from zero tiles")
    # Pad every tile onto a uniform canvas so mixed photo aspect ratios never crash hstack/vstack
    max_h = max(t.shape[0] for t in tiles)
    max_w = max(t.shape[1] for t in tiles)
    channels = tiles[0].shape[2] if tiles[0].ndim == 3 else 1

    norm_tiles = []
    for t in tiles:
        th, tw = t.shape[:2]
        if th == max_h and tw == max_w:
            norm_tiles.append(t)
            continue
        canvas = (
            np.zeros((max_h, max_w, channels), dtype=t.dtype)
            if t.ndim == 3
            else np.zeros((max_h, max_w), dtype=t.dtype)
        )
        y_off = (max_h - th) // 2
        x_off = (max_w - tw) // 2
        canvas[y_off:y_off + th, x_off:x_off + tw] = t
        norm_tiles.append(canvas)

    blank = np.zeros_like(norm_tiles[0])
    padded = norm_tiles + [blank] * (-len(norm_tiles) % per_row)
    rows = [np.hstack(padded[i:i + per_row]) for i in range(0, len(padded), per_row)]
    sheet = np.vstack(rows)
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Failed to encode contact sheet JPEG")
    return buf.tobytes()


def _ask_sheet(
    client,
    tiles: list,
    per_row: int,
    question: str,
    max_completion_tokens: int,
    limiter: RateLimiter | None,
    on_wait: Callable[[float, str], None] | None,
):
    sheet_bytes = _make_sheet(tiles, per_row)
    pref_hint = _build_prompt_prefs() if _build_prompt_prefs is not None else ""
    text = chat(
        client,
        sheet_bytes,
        BRIEF + pref_hint + question,
        max_completion_tokens=max_completion_tokens,
        limiter=limiter,
        on_wait=on_wait,
    )
    return _extract_json(text, expect_list=True)


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return default
    return default


_FACE_MODEL_PATH = Path(__file__).resolve().parent / "_models" / "face_landmarker.task"
# Standard FaceMesh landmark indices for left/right eye EAR calculation
_LEFT_EYE = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE = (362, 385, 387, 263, 373, 380)


def _ear(landmarks, idxs) -> float:
    p = [(landmarks[i].x, landmarks[i].y) for i in idxs]
    v1 = np.hypot(p[1][0] - p[5][0], p[1][1] - p[5][1])
    v2 = np.hypot(p[2][0] - p[4][0], p[2][1] - p[4][1])
    h = np.hypot(p[0][0] - p[3][0], p[0][1] - p[3][1])
    return float((v1 + v2) / (2.0 * h)) if h > 1e-6 else 1.0


def _make_face_landmarker():
    """Load MediaPipe FaceLandmarker if installed & model file exists; otherwise return None."""
    if not _FACE_MODEL_PATH.is_file():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_FACE_MODEL_PATH)),
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
        )
        return vision.FaceLandmarker.create_from_options(opts)
    except Exception:  # noqa: BLE001
        return None


def _eye_visible(landmarks, idxs, min_vis: float = 0.5) -> bool:
    """True only when eye landmarks are reliably visible (not occluded/side-facing)."""
    vals = []
    for i in idxs:
        lm = landmarks[i]
        vis = getattr(lm, "visibility", None)
        pres = getattr(lm, "presence", None)
        if vis is not None:
            vals.append(float(vis))
        elif pres is not None:
            vals.append(float(pres))
    return (min(vals) >= min_vis) if vals else True


def _eyes_clearly_closed(landmarker, frame, ear_threshold: float = 0.16) -> bool:
    """Return True ONLY when a clear frontal face is detected AND both eyes are visible & closed.

    Back-turned, faceless, silhouette, side-profile, sunglasses, or poorly lit shots return False (kept).
    """
    if landmarker is None:
        return False
    try:
        import mediapipe as mp

        rgb = cv2.cvtColor(cv2.resize(frame, (480, max(1, int(480 * frame.shape[0] / frame.shape[1])))), cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            return False  # No clear face -> keep (e.g. back-turned / silhouette shot)
        lm = res.face_landmarks[0]
        # Never reject if either eye is occluded or low-confidence (side-facing, sunglasses, dim light)
        if not (_eye_visible(lm, _LEFT_EYE) and _eye_visible(lm, _RIGHT_EYE)):
            return False
        left_ear = _ear(lm, _LEFT_EYE)
        right_ear = _ear(lm, _RIGHT_EYE)
        return left_ear < ear_threshold and right_ear < ear_threshold
    except Exception:  # noqa: BLE001
        return False


def _phash(frame) -> np.ndarray:
    """64-bit DCT perceptual hash for catching visually similar frames despite slight camera shift."""
    gray = cv2.cvtColor(cv2.resize(frame, (32, 32)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8]
    med = float(np.median(dct[1:, 1:]))
    return (dct > med).ravel()


def _phash_dist(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.count_nonzero(h1 != h2))


def _sharpness(frame) -> float:
    """Laplacian variance sharpness score — higher means crisper (less motion blur)."""
    gray = cv2.cvtColor(cv2.resize(frame, (320, 320)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sample_ids_ffmpeg(
    video: Path,
    sample_fps: float,
    fps: float,
    min_diff: float,
    on_status: Callable[[str], None] | None = None,
) -> list[int] | None:
    """Fast keyframe sampling using FFmpeg (5-10x faster than OpenCV on 4K videos). Returns None on fallback."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if on_status:
            on_status("FFmpeg not found on PATH — falling back to slower OpenCV sampling")
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pattern = str(Path(tmp) / "f_%05d.jpg")
            if on_status:
                on_status(f"Decoding {video.name} with FFmpeg at {sample_fps:.2f} fps...")
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-i", str(video),
                "-vf", f"fps={sample_fps},scale=640:-2",
                "-q:v", "5",
                pattern,
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=180)
            if proc.returncode != 0:
                return None
            files = sorted(Path(tmp).glob("f_*.jpg"))
            if not files:
                return None
            if on_status:
                on_status(f"FFmpeg decoded {len(files)} frames — filtering duplicates & blinks...")
            landmarker = _make_face_landmarker()
            try:
                ids: list[int] = []
                prev_frame = None
                prev_hash = None
                skipped_blink = 0
                skipped_dup = 0
                for idx, fpath in enumerate(files):
                    frame = cv2.imread(str(fpath))
                    if frame is None:
                        continue
                    # Run cheap diff + pHash BEFORE expensive MediaPipe blink detection
                    if prev_frame is not None and _frame_diff(prev_frame, frame) < min_diff:
                        skipped_dup += 1
                        continue
                    cur_hash = _phash(frame)
                    if prev_hash is not None and _phash_dist(prev_hash, cur_hash) <= 10:
                        skipped_dup += 1
                        continue
                    if _eyes_clearly_closed(landmarker, frame):
                        skipped_blink += 1
                        continue
                    approx_id = int(round((idx / max(0.25, sample_fps)) * fps))
                    ids.append(max(0, approx_id))
                    prev_frame = frame
                    prev_hash = cur_hash
                if on_status:
                    on_status(
                        f"Sampling done: kept {len(ids)}/{len(files)} frames "
                        f"(skipped {skipped_dup} dup, {skipped_blink} blink)"
                    )
                return ids
            finally:
                if landmarker is not None:
                    try:
                        landmarker.close()
                    except Exception:  # noqa: BLE001
                        pass
    except Exception:  # noqa: BLE001
        return None


def sample_frame_ids(
    video: Path,
    min_diff: float | None = None,
    provider: str = "groq",
    profile: str = "balanced",
    on_status: Callable[[str], None] | None = None,
) -> tuple[list[int], float, int, dict]:
    """Inspect video duration, pick the automatic chunk plan, and keep sharp open-eyed frames."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    duration = (total / fps) if (fps > 0 and total > 0) else 30.0
    plan = auto_chunk_plan(duration, provider=provider, profile=profile)
    eff_min_diff = float(plan["min_diff"] if min_diff is None else min_diff)

    # Try ultra-fast FFmpeg path first
    ff_ids = _sample_ids_ffmpeg(video, plan["sample_fps"], fps, eff_min_diff, on_status=on_status)
    if ff_ids is not None:
        return ff_ids, fps, total, plan

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    step = max(1, round(fps / max(0.3, plan["sample_fps"])))
    probe_stride = max(1, step // 3)
    landmarker = _make_face_landmarker()

    ids: list[int] = []
    prev_frame = None
    best_id: int | None = None
    best_frame = None
    best_sharp = -1.0
    fallback_id: int | None = None
    fallback_frame = None
    fallback_sharp = -1.0
    n = 0

    try:
        while cap.grab():
            if n % probe_stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    sharp = _sharpness(frame)
                    if sharp > fallback_sharp:
                        fallback_sharp = sharp
                        fallback_id = n
                        fallback_frame = frame
                    if sharp > best_sharp:
                        best_sharp = sharp
                        best_id = n
                        best_frame = frame
            if (n + 1) % step == 0:
                # Run MediaPipe blink check once per window on the sharpest candidate
                chosen_id = best_id if best_id is not None else fallback_id
                chosen_frame = best_frame if best_frame is not None else fallback_frame
                if chosen_id is not None and chosen_frame is not None:
                    if not _eyes_clearly_closed(landmarker, chosen_frame):
                        if prev_frame is None or _frame_diff(prev_frame, chosen_frame) >= min_diff:
                            ids.append(chosen_id)
                            prev_frame = chosen_frame
                best_id, best_frame, best_sharp = None, None, -1.0
                fallback_id, fallback_frame, fallback_sharp = None, None, -1.0
            n += 1

        chosen_id = best_id if best_id is not None else fallback_id
        chosen_frame = best_frame if best_frame is not None else fallback_frame
        if chosen_id is not None and chosen_frame is not None:
            if not _eyes_clearly_closed(landmarker, chosen_frame):
                if prev_frame is None or _frame_diff(prev_frame, chosen_frame) >= min_diff:
                    ids.append(chosen_id)
    finally:
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:  # noqa: BLE001
                pass
        cap.release()
    return ids, fps, total, plan


def chunk_list(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), max(1, size))]


def _write_ranked_extracted(cap, finals: dict[int, dict], extracted_dir: Path, reasons_path: Path, fps: float) -> list[dict]:
    """Immediately write & re-rank all kept frames to _internal/extracted/ and reasons.json."""
    ranked = sorted(finals.values(), key=lambda p: p["score"], reverse=True)
    for old_jpg in extracted_dir.glob("*.jpg"):
        old_jpg.unlink(missing_ok=True)
    for rank_idx, p in enumerate(ranked, 1):
        frame = read_frame(cap, int(p["id"]))
        if frame is None:
            continue
        fname = f"{rank_idx:02d}_frame{int(p['id'])}.jpg"
        p["filename"] = fname
        p.pop("timestamp_sec", None)
        cv2.imwrite(str(extracted_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    _save_json(reasons_path, ranked)
    return ranked


def run(
    video: str | Path,
    client,
    out_dir: str | Path | None = None,
    limiter: RateLimiter | None = None,
    min_diff: float | None = None,
    resume: bool = True,
    on_progress: Callable[[float, str], None] | None = None,
    profile: str = "balanced",
) -> tuple[list[dict], Path]:
    """Automatically chunk a video for qwen/qwen3.8-27b limits, save & rank after every chunk."""
    video_path = Path(video)
    target = Path(out_dir) if out_dir else (DEFAULT_OUTPUT_ROOT / video_path.stem)
    internal_dir = target / "_internal"
    extracted_dir = internal_dir / "extracted"
    shortlist_dir = internal_dir / "shortlisted"
    target.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    shortlist_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = internal_dir / "chunks.json"
    reasons_path = internal_dir / "reasons.json"
    usage_path = DEFAULT_OUTPUT_ROOT / "groq_usage.json"
    if limiter is None:
        limiter = RateLimiter(state_path=usage_path)

    def notify(frac: float, msg: str) -> None:
        if on_progress:
            on_progress(min(max(frac, 0.0), 1.0), msg)

    def on_wait(_wait_sec: float, msg: str) -> None:
        notify(current_frac, msg)

    current_frac = 0.02
    active_provider = "gemini" if isinstance(client, GeminiClient) else "groq"
    notify(current_frac, f"Step 1 of 3 · Scanning video {video_path.name}...")
    candidate_ids, fps, total_frames, plan = sample_frame_ids(
        video_path,
        min_diff=min_diff,
        provider=active_provider,
        profile=profile,
        on_status=lambda m: notify(current_frac, f"Step 1 of 3 · {m}"),
    )
    chunk_size = plan["chunk_size"]
    sheet_cols = plan["sheet_cols"]
    review_batch_size = plan["review_batch_size"]
    chunks = chunk_list(candidate_ids, chunk_size)

    is_gemini = isinstance(client, GeminiClient)
    notify(
        0.04,
        f"Step 1 of 3 · Video split into {len(chunks)} parts "
        f"({'parallel Gemini mode' if is_gemini else 'paced Groq mode'})",
    )

    if not chunks:
        _save_json(reasons_path, [])
        return [], target

    state = _load_json(chunks_path, {}) if resume else {}
    if state.get("video") != str(video_path.name) or state.get("chunk_size") != chunk_size:
        state = {
            "video": str(video_path.name),
            "fps": fps,
            "total_frames": total_frames,
            "sample_fps": plan["sample_fps"],
            "chunk_size": chunk_size,
            "plan": plan,
            "pass1_done": {},
            "pass2_done": {},
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        # --- Pass 1: Parallel on Gemini (up to 3 workers), sequential on Groq ---
        shortlist: list[int] = []
        total_p1 = len(chunks)
        state_lock = threading.Lock()
        pending_p1: list[tuple[int, bytes, set[int]]] = []

        for idx, c_ids in enumerate(chunks):
            key = str(idx)
            if key in state["pass1_done"]:
                picked = [int(x) for x in state["pass1_done"][key]]
                shortlist.extend(picked)
                notify(
                    0.05 + 0.50 * ((idx + 1) / total_p1),
                    f"Step 1 of 3 · Part {idx + 1} of {total_p1} already done — skipped",
                )
                continue
            tiles = []
            valid_ids: set[int] = set()
            for fid in c_ids:
                frame = read_frame(cap, fid)
                if frame is not None:
                    tiles.append(tile(frame, fid, 240))
                    valid_ids.add(fid)
            if tiles:
                pending_p1.append((idx, _make_sheet(tiles, sheet_cols), valid_ids))
            else:
                state["pass1_done"][key] = []
                _save_json(chunks_path, state)

        def _process_p1(item: tuple[int, bytes, set[int]]) -> tuple[int, list[int]]:
            _check_stop(getattr(client, "_stop_event", None))
            idx_i, sheet_bytes, valid_ids_i = item
            pref_hint = _build_prompt_prefs() if _build_prompt_prefs is not None else ""
            q = (
                "Yellow numbers are frame ids. Compare all frames and pick the most visually appealing, "
                "effortlessly cool, Pinterest/Instagram-worthy distinct moments (0, 2, 5, 8, or more). "
                "Prefer atmosphere, personality, pose, and composition over plain brightness or sharpness. "
                "Avoid multiple frames from the exact same moment. Reply with only a JSON list of frame ids."
            )
            text = chat(
                client,
                sheet_bytes,
                BRIEF + pref_hint + q,
                max_completion_tokens=300,
                limiter=limiter,
                on_wait=on_wait,
            )
            raw_picks = _extract_json(text, expect_list=True)
            picked_i: list[int] = []
            for p_item in raw_picks:
                fid = _safe_int(p_item.get("id") if isinstance(p_item, dict) else p_item)
                if fid is not None and fid in valid_ids_i and fid not in picked_i:
                    picked_i.append(fid)
            return idx_i, picked_i

        if pending_p1:
            workers = min(3, len(pending_p1)) if is_gemini else 1
            notify(
                0.08,
                f"Step 1 of 3 · Sending {len(pending_p1)} chunk(s) to {active_provider.title()} "
                f"({workers} parallel)...",
            )
            done_count = total_p1 - len(pending_p1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_process_p1, it) for it in pending_p1]
                for fut in as_completed(futures):
                    idx_done, picked_done = fut.result()
                    with state_lock:
                        for fid in picked_done:
                            frame = read_frame(cap, fid)
                            if frame is not None:
                                cv2.imwrite(str(shortlist_dir / f"frame{fid}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        state["pass1_done"][str(idx_done)] = picked_done
                        _save_json(chunks_path, state)
                        shortlist.extend(picked_done)
                        done_count += 1
                    notify(
                        0.05 + 0.50 * (done_count / total_p1),
                        f"Step 1 of 3 · Part {idx_done + 1} of {total_p1} complete — found {len(picked_done)} promising frames",
                    )

        seen = set()
        shortlist = [x for x in shortlist if not (x in seen or seen.add(x))]

        # --- Fast path on Gemini: skip Pass 2 so batched Step 3 scores picked frames directly (~2x faster!) ---
        if is_gemini:
            finals_fast = {fid: {"id": fid, "score": 8.0, "why": ""} for fid in shortlist}
            ranked = _write_ranked_extracted(cap, finals_fast, extracted_dir, reasons_path, fps)
            state["pass2_done"] = {"0": ranked}
            _save_json(chunks_path, state)
            notify(0.95, f"Step 1 complete — {len(ranked)} frames sent straight to batched scoring (skipped Pass 2)")
            return ranked, target

        # --- Pass 2: Close comparison in sequential chunks (saves & ranks after EVERY chunk!) ---
        review_batches = chunk_list(shortlist, review_batch_size)
        finals: dict[int, dict] = {}
        ranked: list[dict] = []
        total_p2 = max(1, len(review_batches))

        for b_idx, b_ids in enumerate(review_batches):
            key = str(b_idx)
            current_frac = 0.55 + 0.40 * (b_idx / total_p2)
            if key in state["pass2_done"]:
                for p in state["pass2_done"][key]:
                    finals[int(p["id"])] = p
                ranked = _write_ranked_extracted(cap, finals, extracted_dir, reasons_path, fps)
                notify(
                    0.55 + 0.40 * ((b_idx + 1) / total_p2),
                    f"Step 2 of 3 · Reviewing group {b_idx + 1} of {total_p2} already done — skipped",
                )
                continue

            notify(
                current_frac,
                f"Step 2 of 3 · Choosing best poses from group {b_idx + 1} of {total_p2}...",
            )
            frames = {j: f for j in b_ids if (f := read_frame(cap, j)) is not None}
            kept_batch: list[dict] = []
            if frames:
                raw_review = _ask_sheet(
                    client,
                    [tile(f, j, 480) for j, f in frames.items()],
                    2,
                    "Evaluate each photo independently on its own merits — do NOT pick just a single winner. "
                    "If all 4 are sharp, well-posed and postable, keep ALL 4; if 0 are good, return []. "
                    'Reply with only a JSON list like [{"id": 1, "score": 8, "why": "..."}] '
                    "for every photo worth keeping, score out of 10.",
                    max_completion_tokens=700,
                    limiter=limiter,
                    on_wait=on_wait,
                )
                for p in raw_review:
                    if not isinstance(p, dict):
                        continue
                    fid = _safe_int(p.get("id"))
                    if fid is not None and fid in frames:
                        try:
                            score = float(p.get("score", 0))
                        except (TypeError, ValueError):
                            score = 0.0
                        entry = {
                            "id": fid,
                            "score": score,
                            "why": str(p.get("why", "")).strip(),
                        }
                        kept_batch.append(entry)
                        finals[fid] = entry

            state["pass2_done"][key] = kept_batch
            _save_json(chunks_path, state)
            # Save & re-rank immediately after THIS chunk completes
            ranked = _write_ranked_extracted(cap, finals, extracted_dir, reasons_path, fps)
            notify(
                0.55 + 0.40 * ((b_idx + 1) / total_p2),
                f"Step 2 of 3 · Group {b_idx + 1} of {total_p2} done — {len(ranked)} photos picked so far",
            )

        notify(1.0, f"Step 2 of 3 · Finished picking {len(ranked)} photos")
        return ranked, target
    finally:
        cap.release()


if __name__ == "__main__":
    import os
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    # Auto-load GROQ_API_KEY from .env if not already in environment
    if not os.environ.get("GROQ_API_KEY"):
        here = Path(__file__).resolve().parent
        for env_path in (here / ".env", here.parent / ".env", here.parent / "practicezone" / ".env"):
            if env_path.is_file():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith("GROQ_API_KEY="):
                        val = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            os.environ["GROQ_API_KEY"] = val
                            break
            if os.environ.get("GROQ_API_KEY"):
                break
    from groq import Groq

    video_arg = sys.argv[1]
    out_arg = sys.argv[2] if len(sys.argv) >= 3 else None

    def _print_progress(frac: float, msg: str) -> None:
        print(f"[{int(frac * 100):3d}%] {msg}")

    ranked_picks, output_dir = run(
        video_arg,
        Groq(max_retries=2),
        out_dir=out_arg,
        on_progress=_print_progress,
    )
    print(f"Saved {len(ranked_picks)} ranked photos in {output_dir}")
