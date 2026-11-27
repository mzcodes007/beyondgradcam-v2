"""Explanation-quality metrics on patch-level maps against the ground-truth tissue map.

All functions take a saliency map ``s`` and GT tissue map ``tmap`` of shape [G,G] (or flat [N]).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import label as cc_label
from scipy.stats import spearmanr

from core.tissue import TUM

K8 = np.ones((3, 3), bool)


def _prep(s, tmap):
    s = np.asarray(s, dtype=np.float64)
    t = np.asarray(tmap)
    G = int(round(np.sqrt(s.size)))
    return s.reshape(G, G), t.reshape(G, G)


def minmax(s: np.ndarray) -> np.ndarray:
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else np.zeros_like(s, dtype=np.float64)


def top_r_mask(s: np.ndarray, r: int) -> np.ndarray:
    """Boolean mask of the r highest-saliency cells (stable tie-break by index)."""
    flat = s.ravel()
    order = np.argsort(-flat, kind="stable")
    m = np.zeros(flat.size, bool)
    m[order[:r]] = True
    return m.reshape(s.shape)


def morphalign_at_r(s, tmap) -> float:
    """MorphAlign@R (ours) = |TopR(s) ∩ D| / R with D = tumor cells, R = |D|."""
    s, t = _prep(s, tmap)
    D = t == TUM
    R = int(D.sum())
    if R == 0:
        return float("nan")
    return float((top_r_mask(s, R) & D).sum() / R)


def smt(s, tmap) -> float:
    """Saliency Mass on Tumor = Σ_D s̃ / Σ s̃."""
    s, t = _prep(s, tmap)
    n = minmax(s)
    tot = n.sum()
    return float(n[t == TUM].sum() / tot) if tot > 0 else 0.0


def blr(s, tmap) -> float:
    """Boundary Leakage Rate (↓) = mass on non-tumor cells 8-adjacent to tumor / total non-tumor mass."""
    s, t = _prep(s, tmap)
    n = minmax(s)
    D = t == TUM
    ring = binary_dilation(D, K8) & ~D
    non = n[~D].sum()
    return float(n[ring].sum() / non) if non > 0 else 0.0


def region_coherence(s, tmap) -> float:
    """1 − (pooled within-region variance / total variance); regions = GT connected components."""
    s, t = _prep(s, tmap)
    n = minmax(s)
    tot = n.var()
    if tot == 0:
        return float("nan")
    within = 0.0
    for c in np.unique(t):
        lab, k = cc_label(t == c, structure=K8)
        for i in range(1, k + 1):
            v = n[lab == i]
            within += v.size * v.var()
    return float(1 - within / n.size / tot)


def loc_iou(s, tmap) -> float:
    s, t = _prep(s, tmap)
    D = t == TUM
    R = int(D.sum())
    if R == 0:
        return float("nan")
    m = top_r_mask(s, R)
    return float((m & D).sum() / (m | D).sum())


def pointing(s, tmap) -> float:
    s, t = _prep(s, tmap)
    return float(t.ravel()[int(np.argmax(s.ravel()))] == TUM)


def spearman(a, b) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else 0.0


LOCALIZATION = {"morphalign": morphalign_at_r, "smt": smt, "blr": blr, "coherence": region_coherence,
                "loc_iou": loc_iou, "pointing": pointing}


def all_localization(s, tmap) -> dict[str, float]:
    return {k: f(s, tmap) for k, f in LOCALIZATION.items()}


def aopc_deletion(probs: np.ndarray) -> float:
    """AOPC (MoRF): mean over steps k≥1 of p(0) − p(k). ``probs[k]`` after removing k·10% patches."""
    return float(np.mean(probs[0] - probs[1:]))


def insertion_auc(probs: np.ndarray) -> float:
    """Area under the insertion curve over x ∈ [0,1] (trapezoid)."""
    x = np.linspace(0, 1, len(probs))
    return float(np.trapezoid(probs, x) if hasattr(np, "trapezoid") else np.trapz(probs, x))
