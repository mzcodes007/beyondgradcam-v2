"""Model-parameter randomisation sanity check (Adebayo et al., 2018), cascading from the top layer.

For each cascade step k the top-k parameterised layers of the aggregator are re-initialised and the
explanation recomputed. Spearman ρ between original and randomised maps: lower = the explanation
depends on the learned model (good).
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from eval.metrics_xai import spearman


def cascade_layers(model: torch.nn.Module) -> list[str]:
    """Leaf modules with parameters, from output (top) to input (bottom)."""
    names = [n for n, m in model.named_modules() if len(list(m.children())) == 0 and any(True for _ in m.parameters(recurse=False))]
    return names[::-1]


def randomised_models(model: torch.nn.Module, seed: int = 0):
    """Yield (layer_name, model copy with that layer and all layers above re-initialised)."""
    m = copy.deepcopy(model)
    g = torch.Generator(device="cpu").manual_seed(seed)
    mods = dict(m.named_modules())
    for name in cascade_layers(model):
        with torch.no_grad():
            for p in mods[name].parameters(recurse=False):
                sd = float(p.std()) if p.numel() > 1 else 0.02
                p.copy_(torch.randn(p.shape, generator=g).to(p.device) * max(sd, 0.02))
        yield name, m


def sanity_rhos(explain_fn, model, H, P, seed: int = 0) -> list[float]:
    """Spearman ρ per cascade step for one slide. ``explain_fn(model, H, P) -> map``."""
    ref = explain_fn(model, H, P)
    return [spearman(ref, explain_fn(m, H, P)) for _, m in randomised_models(model, seed)]


def summarise(curves: list[list[float]]) -> dict:
    if not curves:
        return {"rho_mean": float("nan"), "curve": []}
    L = min(len(c) for c in curves)
    arr = np.array([c[:L] for c in curves])
    return {"rho_mean": float(np.abs(arr).mean()), "rho_final": float(np.abs(arr[:, -1]).mean()),
            "curve": arr.mean(0).tolist()}
