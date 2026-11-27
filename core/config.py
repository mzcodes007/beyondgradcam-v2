"""Config loading: default.yaml deep-merged with a budget file and CLI overrides."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


class Cfg(dict):
    """A dict with attribute access (recursive). Missing keys raise AttributeError."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:  # pragma: no cover - defensive
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def deep_merge(base: dict, over: dict) -> dict:
    """Return a new dict: ``over`` merged recursively into ``base``."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_override(cfg: dict, dotted: str, value: Any) -> None:
    """Set ``cfg[a][b][c] = value`` for ``dotted='a.b.c'``."""
    parts = dotted.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def load_config(budget: str | None = None, overrides: list[str] | None = None) -> Cfg:
    """Load ``configs/default.yaml`` + ``configs/budgets/{budget}.yaml`` + ``key=value`` overrides."""
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    if budget and budget != "default":
        bfile = CONFIG_DIR / "budgets" / f"{budget}.yaml"
        if not bfile.exists():
            raise FileNotFoundError(f"Unknown budget '{budget}' (no {bfile})")
        cfg = deep_merge(cfg, yaml.safe_load(bfile.read_text(encoding="utf-8")) or {})
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got '{ov}'")
        k, v = ov.split("=", 1)
        apply_override(cfg, k.strip(), yaml.safe_load(v))
    return _wrap(cfg)


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Standard CLI flags shared by every entry point."""
    p.add_argument("--budget", default="smoke", help="smoke | fast | full | default")
    p.add_argument("--set", dest="overrides", action="append", default=[], help="key.sub=value")
    p.add_argument("--force", action="store_true", help="redo even if outputs exist")
    return p


def config_from_args(args: argparse.Namespace) -> Cfg:
    return load_config(args.budget, args.overrides)


def resolve(cfg: Cfg, key: str) -> Path:
    """Resolve ``cfg.paths[key]`` to an absolute path (relative paths are relative to repo root)."""
    p = Path(cfg.paths[key])
    return p if p.is_absolute() else (ROOT / p)
