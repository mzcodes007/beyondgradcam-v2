"""OOD detection: Mahalanobis distance on bag embeddings (class-conditional Gaussians, shared
covariance) and the energy score of the tissue head on patches."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score


def mahalanobis_fit(Z: np.ndarray, y: np.ndarray, eps: float = 1e-3) -> dict:
    Z = np.asarray(Z, dtype=np.float64)
    classes = np.unique(y)
    mus = np.stack([Z[y == c].mean(0) for c in classes])
    centered = np.concatenate([Z[y == c] - mus[i] for i, c in enumerate(classes)])
    cov = centered.T @ centered / len(centered)
    cov += eps * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return {"mus": mus, "prec": np.linalg.pinv(cov), "classes": classes}


def mahalanobis_score(Z: np.ndarray, stats: dict) -> np.ndarray:
    """Higher = more out-of-distribution (min distance to a class mean)."""
    Z = np.asarray(Z, dtype=np.float64)
    d = [np.einsum("nd,de,ne->n", Z - m, stats["prec"], Z - m) for m in stats["mus"]]
    return np.min(np.stack(d, 1), 1)


def energy_score(logits: np.ndarray) -> np.ndarray:
    """Higher = more OOD (negative free energy flipped: E = −logsumexp(logits))."""
    return -logsumexp(np.asarray(logits, dtype=np.float64), axis=-1)


def ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[id_scores, ood_scores]
    thr = np.quantile(id_scores, 0.95)  # keep 95% of in-distribution
    return {"auroc": float(roc_auc_score(y, s)), "fpr_at_95tpr": float((ood_scores <= thr).mean()),
            "threshold_95": float(thr)}
