"""Safe ZIP export builder for ModelStudio AI (Phase 2 ready)."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from editing import apply_crop_variant, apply_preset
from PIL import Image, ImageOps


def build_export_zip(
    run_dir: Path,
    photo_records: list[dict[str, Any]],
    crop_choices: dict[str, str] | None = None,
    preset: str = "Original",
    include_originals: bool = True,
    include_crop_variants: bool = True,
    include_json_report: bool = True,
) -> bytes:
    """Build an in-memory ZIP with safe path resolution under `run_dir/_internal/extracted`."""
    extracted_root = (run_dir / "_internal" / "extracted").resolve()
    crops = crop_choices or {}
    buf = io.BytesIO()
    exported_ids: list[str] = []

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rec in photo_records:
            name = Path(str(rec.get("name", ""))).name
            if not name:
                continue
            src = (extracted_root / name).resolve()
            if not src.is_file() or extracted_root not in src.parents:
                continue
            pid = str(rec.get("id") or src.stem)
            exported_ids.append(pid)

            if include_originals:
                zf.write(src, arcname=f"ModelStudio_Export/Originals/{name}")

            if include_crop_variants:
                variant = crops.get(pid, "Original (Full)")
                with Image.open(src) as im:
                    out = ImageOps.exif_transpose(im).convert("RGB")
                    out = apply_crop_variant(out, variant)
                    if preset and preset != "Original":
                        out = apply_preset(out, preset)
                    jb = io.BytesIO()
                    out.save(jb, "JPEG", quality=95)
                    zf.writestr(f"ModelStudio_Export/Crop_Variants/{src.stem}.jpg", jb.getvalue())

        if include_json_report:
            zf.writestr(
                "ModelStudio_Export/Reports/photo_scores.json",
                json.dumps(photo_records, indent=2),
            )

        manifest = {
            "project": run_dir.name,
            "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(exported_ids),
            "photo_ids": exported_ids,
            "preset": preset,
            "include_originals": include_originals,
            "include_crop_variants": include_crop_variants,
        }
        zf.writestr("ModelStudio_Export/manifest.json", json.dumps(manifest, indent=2))

    return buf.getvalue()
