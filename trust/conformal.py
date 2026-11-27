"""Split conformal prediction for binary slide classification (LAC and APS).

A prediction set of size 2 ({benign, cancer}) or 0 means the model cannot commit at the requested
coverage → "Uncertain – defer to pathologist".
"""
from __future__ import annotations

import numpy as np

LABELS = ["benign", "cancer"]


def _probs2(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.stack([1 - p, p], 1)


def _qhat(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def lac_fit(p_val: np.ndarray, y_val: np.ndarray, alpha: float) -> float:
    P = _probs2(p_val)
    return _qhat(1 - P[np.arange(len(y_val)), y_val.astype(int)], alpha)


def lac_sets(p: np.ndarray, qhat: float) -> np.ndarray:
    """Boolean ``[n,2]`` membership."""
    return (1 - _probs2(p)) <= qhat


def _aps_scores(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    order = np.argsort(-P, 1)
    cum = np.cumsum(np.take_along_axis(P, order, 1), 1)
    rank = np.argmax(order == y[:, None], 1)
    return cum[np.arange(len(y)), rank]


def aps_fit(p_val: np.ndarray, y_val: np.ndarray, alpha: float) -> float:
    return _qhat(_aps_scores(_probs2(p_val), y_val.astype(int)), alpha)


def aps_sets(p: np.ndarray, qhat: float) -> np.ndarray:
    P = _probs2(p)
    order = np.argsort(-P, 1)
    sorted_p = np.take_along_axis(P, order, 1)
    cum = np.cumsum(sorted_p, 1)
    include_sorted = (cum - sorted_p) < qhat  # include until the cumulative mass reaches qhat
    include_sorted[:, 0] = True
    sets = np.zeros_like(P, dtype=bool)
    np.put_along_axis(sets, order, include_sorted, 1)
    return sets


def evaluate(sets: np.ndarray, y: np.ndarray) -> dict:
    size = sets.sum(1)
    return {"coverage": float(sets[np.arange(len(y)), y.astype(int)].mean()),
            "avg_set_size": float(size.mean()),
            "deferral_rate": float((size != 1).mean()),
            "empty_rate": float((size == 0).mean())}


def decision(set_row: np.ndarray) -> str:
    if set_row.sum() == 1:
        return LABELS[int(np.argmax(set_row))]
    return "defer"
