"""Access to cached features, tissue-head probabilities and mosaics."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.config import resolve


def available(cfg) -> tuple[list[str], str]:
    """Backbones actually extracted (may differ from config if a download failed) and the primary."""
    f = resolve(cfg, "work") / "features" / "available.json"
    if not f.exists():
        return list(cfg.features.backbones), cfg.features.primary
    d = json.loads(f.read_text())
    prim = d["primary"] if d["primary"] in d["backbones"] else d["backbones"][-1]
    return d["backbones"], prim


def baseline_backbone(cfg) -> str:
    bbs, prim = available(cfg)
    return cfg.mil.baseline_backbone if cfg.mil.baseline_backbone in bbs else prim


def feat_dir(cfg, backbone: str) -> Path:
    return resolve(cfg, "work") / "features" / backbone


@lru_cache(maxsize=32)
def _load(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def load_feats(cfg, backbone: str, source: str, variant: str | None = None) -> np.ndarray:
    """``source`` is 'nct100k' or 'val7k'; ``variant`` selects a perturbed val7k copy."""
    name = f"{source}__{variant}.npy" if variant else f"{source}.npy"
    return _load(str(feat_dir(cfg, backbone) / name))


def load_logits(cfg, backbone: str, source: str, variant: str | None = None) -> np.ndarray:
    """Tissue-head logits ``[N,9]`` for a cached feature file."""
    name = f"logits_{source}__{variant}.npy" if variant else f"logits_{source}.npy"
    return _load(str(feat_dir(cfg, backbone) / name))


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def load_probs(cfg, backbone: str, source: str, variant: str | None = None) -> np.ndarray:
    return softmax(load_logits(cfg, backbone, source, variant))
