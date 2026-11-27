"""API settings from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts")).resolve()
DEMO_MODE = os.environ.get("DEMO_MODE", "1") not in ("0", "false", "False")
DB_PATH = Path(os.environ.get("APP_DB", ARTIFACTS / "app.db"))
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
MAX_UPLOAD_PATCHES = 64
DOCS_DIR = ROOT / "docs"
