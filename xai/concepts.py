"""Concept attributions for MorphSal-MIL's hybrid bottleneck: y = w_cᵀc + w_rᵀr + b.

Because the final head is linear, c_k·∂y/∂c_k = c_k·w_k exactly; the residual and bias are reported
as separate waterfall bars so the bars sum to the logit.
"""
from __future__ import annotations

import torch

from core.tissue import CLASSES, NAMES


@torch.no_grad()
def concept_waterfall(model, H: torch.Tensor, P: torch.Tensor) -> dict:
    out = model(H, P)
    if not getattr(model, "use_concept", False):
        return {"available": False}
    c = out["concepts"][0]
    Z = out["Z"]
    r = model.residual(Z)[0]
    W = model.head.weight[0]
    k = len(CLASSES)
    contrib = (c * W[:k]).cpu().numpy()
    res = float((r * W[k:]).sum())
    bias = float(model.head.bias[0])
    items = [{"concept": cl, "name": NAMES[cl], "activation": float(c[i]), "weight": float(W[i]),
              "contribution": float(contrib[i])} for i, cl in enumerate(CLASSES)]
    items.sort(key=lambda d: -abs(d["contribution"]))
    return {"available": True, "bias": bias, "residual": res, "concepts": items,
            "logit": float(out["logit"][0]), "check_sum": bias + res + float(contrib.sum())}
