"""Slide-level classification metrics with bootstrap CIs and a paired bootstrap test."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score, roc_curve)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error for binary probabilities (confidence of the predicted class)."""
    y, p = np.asarray(y), np.asarray(p)
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict:
    """Bin-wise mean predicted probability vs observed positive rate (for reliability diagrams)."""
    edges = np.linspace(0, 1, n_bins + 1)
    out = {"mean_pred": [], "frac_pos": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            out["mean_pred"].append(float(p[m].mean()))
            out["frac_pos"].append(float(y[m].mean()))
            out["count"].append(int(m.sum()))
    return out


def sens_at_spec(y: np.ndarray, s: np.ndarray, spec: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def cls_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict:
    """Metrics for calibrated probabilities ``p`` (threshold 0.5 for hard predictions)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= 0.5).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "auc": safe_auc(y, p),
        "auprc": float(average_precision_score(y, p)) if two else float("nan"),
        "bal_acc": float(balanced_accuracy_score(y, yhat)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "sens_at_95spec": sens_at_spec(y, p) if two else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, n_bins),
        "n": int(len(y)), "n_pos": int(y.sum()),
    }


def bootstrap_ci(y: np.ndarray, s: np.ndarray, fn=safe_auc, n: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], s[i]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_p(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n: int = 1000, seed: int = 42) -> dict:
    """Two-sided paired bootstrap test of AUC(a) − AUC(b)."""
    rng = np.random.default_rng(seed)
    obs = safe_auc(y, s_a) - safe_auc(y, s_b)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(safe_auc(y[i], s_a[i]) - safe_auc(y[i], s_b[i]))
    d = np.asarray(diffs)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) else float("nan")
    return {"delta_auc": float(obs), "p_value": float(min(1.0, p)), "n_boot": int(len(d))}


def stratified_auc(y: np.ndarray, s: np.ndarray, bins: np.ndarray, n_bins: int = 4) -> list[float]:
    """AUC of each witness bin's positives against all negatives."""
    neg = y == 0
    out = []
    for b in range(n_bins):
        m = neg | ((y == 1) & (bins == b))
        out.append(safe_auc(y[m], s[m]) if ((y == 1) & (bins == b)).any() else float("nan"))
    return out
