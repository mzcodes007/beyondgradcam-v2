"""Slide-level explanation methods. Each returns a patch-level saliency vector ``[N]`` (reshape to G×G).

Gradient/perturbation methods (Emb-GradCAM, Emb-GradCAM++, IG, KernelSHAP) are applied to the
ABMIL baseline, raw attention to ABMIL, rollout to TransMIL, and the MorphSal map to MorphSal-MIL.
All take the bag ``H[1,N,D]`` and tissue probabilities ``P[1,N,9]``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from models.mil import attention_rollout
from models.morphsal import morphsal_map

# which trained model each method explains
METHOD_MODEL = {"attention": "abmil", "emb_gradcam": "abmil", "emb_gradcampp": "abmil", "ig": "abmil",
                "kernelshap": "abmil", "rollout": "transmil", "morphsal": "morphsal"}


@dataclass
class Baseline:
    """Benign-mean embedding and its tissue distribution (used for every patch 'removal')."""
    h: torch.Tensor  # [D]
    p: torch.Tensor  # [9]


def _logit(model, H, P) -> torch.Tensor:
    return model(H, P.expand(H.shape[0], -1, -1) if P.shape[0] != H.shape[0] else P)["logit"]


def raw_attention(model, H, P, **_) -> np.ndarray:
    with torch.no_grad():
        return model(H, P)["attn"][0].float().cpu().numpy()


def _grads(model, H, P) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    Hg = H.detach().clone().requires_grad_(True)
    y = _logit(model, Hg, P).sum()
    (g,) = torch.autograd.grad(y, Hg)
    return Hg.detach()[0], g[0]


def emb_gradcam(model, H, P, **_) -> np.ndarray:
    """α_d = mean_i ∂y/∂H_id ; s_i = ReLU(Σ_d α_d H_id)."""
    A, g = _grads(model, H, P)
    alpha = g.mean(0)
    return torch.relu((A * alpha).sum(-1)).cpu().numpy()


def emb_gradcampp(model, H, P, **_) -> np.ndarray:
    """GradCAM++ weights with the exp-logit closed form for higher-order derivatives."""
    A, g = _grads(model, H, P)
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + A.sum(0, keepdim=True) * g3
    aij = torch.where(denom != 0, g2 / (denom + 1e-12), torch.zeros_like(g2))
    w = (aij * torch.relu(g)).sum(0)
    return torch.relu((A * w).sum(-1)).cpu().numpy()


def integrated_gradients(model, H, P, base: Baseline, steps: int = 32, **_) -> np.ndarray:
    """IG on the embedding matrix with the benign-mean baseline; summed over D."""
    b = base.h.view(1, 1, -1).expand_as(H)
    try:
        from captum.attr import IntegratedGradients

        ig = IntegratedGradients(lambda x: _logit(model, x, P))
        att = ig.attribute(H, baselines=b, n_steps=steps, internal_batch_size=steps)
    except ImportError:  # pragma: no cover - fallback: Riemann (trapezoid) IG
        alphas = torch.linspace(0, 1, steps, device=H.device).view(-1, 1, 1)
        X = (b + alphas * (H - b)).detach().requires_grad_(True)
        y = _logit(model, X, P).sum()
        (g,) = torch.autograd.grad(y, X)
        att = (H - b) * g.mean(0, keepdim=True)
    return att[0].sum(-1).detach().cpu().numpy()


def kernel_shap(model, H, P, base: Baseline, n_samples: int = 300, seed: int = 42, **_) -> np.ndarray:
    """KernelSHAP with one feature per patch; 'absent' patches take the benign-mean embedding."""
    N = H.shape[1]
    mask = torch.arange(N, device=H.device).view(1, N, 1).expand_as(H)
    b = base.h.view(1, 1, -1).expand_as(H)
    torch.manual_seed(seed)
    from captum.attr import KernelShap

    ks = KernelShap(lambda x: _logit(model, x, P))
    att = ks.attribute(H, baselines=b, feature_mask=mask, n_samples=n_samples, perturbations_per_eval=50)
    return att[0, :, 0].detach().cpu().numpy()


def transmil_rollout(model, H, P, **_) -> np.ndarray:
    with torch.no_grad():
        out = model(H, P, return_attn=True)
        return attention_rollout(out["layer_attn"])[0].float().cpu().numpy()


def morphsal_saliency(model, H, P, steps: int = 2, **_) -> np.ndarray:
    with torch.no_grad():
        out = model(H, P)
        return morphsal_map(out["attn"], out["gate"], steps)[0].float().cpu().numpy()


METHODS = {"attention": raw_attention, "emb_gradcam": emb_gradcam, "emb_gradcampp": emb_gradcampp,
           "ig": integrated_gradients, "kernelshap": kernel_shap, "rollout": transmil_rollout,
           "morphsal": morphsal_saliency}


def explain(method: str, model, H, P, base: Baseline, cfg) -> np.ndarray:
    kw = {"base": base, "steps": cfg.xai.ig_steps if method == "ig" else cfg.mil.smoothing_steps,
          "n_samples": cfg.xai.shap_samples, "seed": cfg.seed}
    return METHODS[method](model, H, P, **kw)


@torch.no_grad()
def probs_for(model, Hs: torch.Tensor, Ps: torch.Tensor, T: float = 1.0, chunk: int = 64) -> np.ndarray:
    out = [torch.sigmoid(model(Hs[i:i + chunk], Ps[i:i + chunk])["logit"] / T) for i in range(0, len(Hs), chunk)]
    return torch.cat(out).float().cpu().numpy()


def replaced(H: torch.Tensor, P: torch.Tensor, masks: torch.Tensor, base: Baseline) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch of bags where ``masks[k,i]`` (bool) patches are replaced by the benign baseline."""
    K = masks.shape[0]
    m = masks.unsqueeze(-1)
    Hk = torch.where(m, base.h.view(1, 1, -1), H.expand(K, -1, -1))
    Pk = torch.where(m, base.p.view(1, 1, -1), P.expand(K, -1, -1))
    return Hk, Pk
