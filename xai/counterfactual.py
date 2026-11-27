"""Counterfactual minimal evidence set: remove the most salient patches (replace with the benign-mean
embedding) in saliency order until the calibrated prediction flips to benign."""
from __future__ import annotations

import numpy as np
import torch

from xai.slide_methods import Baseline, probs_for, replaced


def minimal_evidence_set(model, H: torch.Tensor, P: torch.Tensor, saliency: np.ndarray, base: Baseline,
                         T: float = 1.0, max_frac: float = 0.5, thr: float = 0.5) -> dict:
    N = H.shape[1]
    p0 = float(probs_for(model, H, P, T)[0])
    if p0 < thr:
        return {"applicable": False, "reason": "slide is already predicted benign", "p_original": p0}
    order = np.argsort(-np.asarray(saliency).ravel(), kind="stable")
    kmax = max(1, int(N * max_frac))
    masks = torch.zeros(kmax, N, dtype=torch.bool, device=H.device)
    for k in range(kmax):
        masks[k, torch.as_tensor(order[:k + 1].copy(), device=H.device)] = True
    Hk, Pk = replaced(H, P, masks, base)
    probs = probs_for(model, Hk, Pk, T)
    flip = np.flatnonzero(probs < thr)
    if len(flip) == 0:
        return {"applicable": True, "found": False, "p_original": p0, "max_removed": kmax,
                "p_after_max": float(probs[-1]), "curve": probs[: min(kmax, 64)].tolist()}
    k = int(flip[0]) + 1
    return {"applicable": True, "found": True, "size": k, "cells": order[:k].tolist(), "p_original": p0,
            "p_flipped": float(probs[k - 1]), "curve": probs[: min(kmax, max(k + 8, 16))].tolist()}
