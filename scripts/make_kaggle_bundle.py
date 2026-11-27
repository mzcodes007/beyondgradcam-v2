"""Zip the pipeline code (no web app, no data) into dist/beyondgradcam_code.zip for upload as a
Kaggle dataset. Re-run and upload a new dataset version whenever the code changes."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["core", "configs", "data", "features", "models", "train", "xai", "trust", "biomarkers", "eval",
           "kaggle", "scripts", "docs"]
FILES = ["requirements-kaggle.txt", "requirements.txt", "pyproject.toml", "README.md"]


def main() -> Path:
    out = ROOT / "dist" / "beyondgradcam_code.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in INCLUDE:
            for f in (ROOT / d).rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    z.write(f, Path("bgc") / f.relative_to(ROOT))
        for f in FILES:
            if (ROOT / f).exists():
                z.write(ROOT / f, Path("bgc") / f)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} KB)")
    return out


if __name__ == "__main__":
    main()
