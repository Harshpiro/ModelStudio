# ModelStudio AI

Local posing-video to ranked editorial photo curation studio.

## Structure

```text
ModelStudio/
├── ai_pick.py              # FFmpeg/OpenCV sampling, blink filter, chunked vision selection
├── worker.py               # Background multi-video/photo analysis & scoring worker
├── server.py               # FastAPI backend serving the modern animated web UI
├── app.py                  # Legacy Streamlit UI
├── intelligence/           # Central photo intelligence layer
│   ├── photo_intelligence.py
│   ├── aesthetic_scoring.py
│   ├── preference_engine.py
│   ├── similarity_engine.py
│   └── confidence_engine.py
├── feedback/               # User feedback storage & preference distillation
│   ├── feedback.py
│   └── feedback.json       # Local only (gitignored)
├── editing/                # Stage 2 presets, crop variants & future edit pipeline
│   ├── presets.py
│   ├── variants.py
│   └── edit_pipeline.py
├── export/                 # Safe ZIP export engine (Phase 2)
│   └── zip_export.py
├── web/                    # Dark editorial SPA frontend
│   └── index.html
├── _models/                # Local MediaPipe models (gitignored)
└── output/                 # Numbered project runs & usage logs (gitignored)
```

## Run

```powershell
cd C:\vscode\ModelStudio
python server.py
```

Open `http://127.0.0.1:8000`.
API keys are auto-loaded from `.env`, `..\.env`, or `..\practicezone\.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`).
