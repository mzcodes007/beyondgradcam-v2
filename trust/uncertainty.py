"""Uncertainty: deep ensembles over seeds, MC-dropout, risk–coverage for selective prediction."""
from __future__ import annotations

import numpy as np
import torch


def ensemble(probs_by_seed: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.stack(probs_by_seed)
    return a.mean(0), a.std(0)


@torch.no_grad()
def mc_dropout(model, bagset, passes: int = 20, T: float = 1.0, batch: int = 64, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std of sigmoid(logit/T) with dropout active at inference."""
    torch.manual_seed(seed)
    model.train()  # activates dropout; no BatchNorm in these models
    out = []
    for _ in range(passes):
        ps = []
        for i in range(0, len(bagset), batch):
            idx = torch.arange(i, min(i + batch, len(bagset)), device=bagset.device)
            ps.append(torch.sigmoid(model(*bagset.batch(idx))["logit"] / T).float().cpu().numpy())
        out.append(np.concatenate(ps))
    model.eval()
    a = np.stack(out)
    return a.mean(0), a.std(0)


def risk_coverage(y: np.ndarray, p: np.ndarray, uncertainty: np.ndarray | None = None) -> dict:
    """Selective prediction: abstain on the most uncertain first. Returns curve + AURC."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    conf = np.abs(p - 0.5) if uncertainty is None else -np.asarray(uncertainty)
    order = np.argsort(-conf, kind="stable")
    err = ((p[order] >= 0.5).astype(int) != y[order]).astype(float)
    n = len(y)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    idx = np.unique(np.linspace(0, n - 1, min(n, 50)).astype(int))
    return {"coverage": cov[idx].tolist(), "risk": risk[idx].tolist(), "aurc": float(risk.mean()),
            "risk_at_80cov": float(risk[int(0.8 * n) - 1]) if n >= 5 else float("nan")}
