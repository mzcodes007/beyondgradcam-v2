"""Provenance stamping and the only sanctioned way to write a results JSON.

Every number shown anywhere (UI, figures, RESULTS_FOR_REPORT.md) must come from a file
written by :func:`write_results`, which records seed, config, git hash, package versions
and the SMOKE flag. Readers use :func:`read_results` and propagate ``is_smoke``.
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
import random
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from core.config import ROOT

SMOKE_WATERMARK = "SMOKE TEST – NOT REAL RESULTS"
DISCLAIMER = "Research use only – not for clinical diagnosis."

_PKGS = ["torch", "numpy", "scipy", "scikit-learn", "timm", "transformers", "pandas", "captum",
         "faiss-cpu", "torchstain", "grad-cam"]


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU + CUDA) and enable deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:  # pragma: no cover
        pass


def git_hash() -> str:
    for exe in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            out = subprocess.run([exe, "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                 text=True, timeout=5)
            if out.returncode == 0:
                return out.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            continue
    return "unknown"


def package_versions() -> dict[str, str]:
    vers: dict[str, str] = {"python": platform.python_version()}
    for p in _PKGS:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = "not-installed"
    return vers


def provenance(cfg: dict) -> dict[str, Any]:
    return {
        "seed": cfg.get("seed"),
        "budget": cfg.get("budget"),
        "is_smoke": bool(cfg.get("is_smoke")),
        "watermark": SMOKE_WATERMARK if cfg.get("is_smoke") else None,
        "git_hash": git_hash(),
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "packages": package_versions(),
        "config": cfg,
    }


def _default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_results(path: str | Path, payload: dict[str, Any], cfg: dict) -> Path:
    """Write ``payload`` with a ``_provenance`` block. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"_provenance": provenance(cfg), **payload}
    path.write_text(json.dumps(data, indent=2, default=_default), encoding="utf-8")
    return path


def read_results(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def is_smoke(res: dict | None) -> bool:
    return bool(res and res.get("_provenance", {}).get("is_smoke"))


def dump_json(path: str | Path, obj: Any) -> None:
    """Plain JSON writer for non-metric data (mosaic layouts, evidence bundles)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=_default), encoding="utf-8")
