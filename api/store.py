"""Read-only access to precomputed cases, uploads and results inside the artifacts folder."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from api.settings import ARTIFACTS

RESULT_FILES = ["headline", "tissue_head", "cls_metrics", "xai_metrics", "trust", "biomarkers", "ablations",
                "run_summary", "training_summary"]


def cases_dir() -> Path:
    return ARTIFACTS / "demo_cases"


def uploads_dir() -> Path:
    d = ARTIFACTS / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def case_dir(case_id: str) -> Path | None:
    if "/" in case_id or "\\" in case_id or ".." in case_id:
        return None
    for base in (cases_dir(), uploads_dir()):
        d = base / case_id
        if (d / "evidence.json").exists():
            return d
    return None


def static_prefix(case_id: str) -> str:
    d = case_dir(case_id)
    return f"/static/{'uploads' if d and d.parent.name == 'uploads' else 'cases'}/{case_id}"


@lru_cache(maxsize=1)
def index() -> dict:
    f = cases_dir() / "index.json"
    return json.loads(f.read_text()) if f.exists() else {"cases": [], "is_smoke": False}


@lru_cache(maxsize=64)
def _evidence(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def evidence(case_id: str) -> dict | None:
    d = case_dir(case_id)
    if d is None:
        return None
    f = d / "evidence.json"
    return _evidence(str(f), f.stat().st_mtime)


def meta() -> dict:
    f = ARTIFACTS / "models" / "meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def results() -> dict:
    rdir = ARTIFACTS / "results"
    out = {}
    for k in RESULT_FILES:
        f = rdir / f"{k}.json"
        if f.exists():
            out[k] = json.loads(f.read_text())
    md = rdir / "RESULTS_FOR_REPORT.md"
    out["report_md"] = md.read_text(encoding="utf-8") if md.exists() else None
    figs = rdir / "figures"
    out["figures"] = sorted(p.name for p in figs.glob("*.png")) if figs.exists() else []
    out["is_smoke"] = any(v.get("_provenance", {}).get("is_smoke") for v in out.values() if isinstance(v, dict))
    return out


def clear_caches() -> None:
    index.cache_clear()
    _evidence.cache_clear()
