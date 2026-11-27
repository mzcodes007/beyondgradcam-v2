"""Training losses, including the Boundary-Consistency loss L_bc (ours)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from core.tissue import TUM
from models.graph import edge_list, grid_size


def normalise_max(a: torch.Tensor) -> torch.Tensor:
    return a / a.amax(1, keepdim=True).clamp_min(1e-8)


def boundary_consistency_loss(attn: torch.Tensor, P: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """L_bc = mean_S (ã_i − ã_j)² + mean_B max(0, m − |ã_i − ã_j|).

    Regions are the argmax of the (detached) tissue-head distributions. S = same-region edges;
    B = cross-boundary edges where exactly one endpoint is tumor. ã = attention / max.
    """
    G = grid_size(attn.shape[1])
    e = edge_list(G, attn.device)
    a = normalise_max(attn)
    reg = P.detach().argmax(-1)
    ai, aj = a[:, e[:, 0]], a[:, e[:, 1]]
    ri, rj = reg[:, e[:, 0]], reg[:, e[:, 1]]
    same = ri == rj
    cross = (ri == TUM) ^ (rj == TUM)
    loss = attn.new_zeros(())
    if same.any():
        loss = loss + ((ai - aj) ** 2)[same].mean()
    if cross.any():
        loss = loss + F.relu(margin - (ai - aj).abs())[cross].mean()
    return loss


def tv_loss(attn: torch.Tensor) -> torch.Tensor:
    """Graph total variation of max-normalised attention over 8-neighbour edges."""
    G = grid_size(attn.shape[1])
    e = edge_list(G, attn.device)
    a = normalise_max(attn)
    return (a[:, e[:, 0]] - a[:, e[:, 1]]).abs().mean()


def concept_loss(concept_logits: torch.Tensor, composition: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(concept_logits, composition.clamp(0, 1))


def frac_loss(frac: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(frac, target, beta=0.05)


def total_loss(model, out: dict, y: torch.Tensor, P: torch.Tensor, comp: torch.Tensor, frac: torch.Tensor,
               lam: dict) -> tuple[torch.Tensor, dict]:
    """Combine the loss terms that apply to ``model``; returns (loss, parts)."""
    parts = {"ce": F.binary_cross_entropy_with_logits(out["logit"], y.float())}
    name = getattr(model, "name", "")
    if name == "morphsal":
        if lam["bc"] > 0:
            parts["bc"] = lam["bc"] * boundary_consistency_loss(out["attn"], P, lam["margin"])
        if lam["tv"] > 0:
            parts["tv"] = lam["tv"] * tv_loss(out["attn"])
        if lam["cpt"] > 0 and model.use_concept:
            parts["cpt"] = lam["cpt"] * concept_loss(out["concept_logits"], comp)
        if lam["frac"] > 0:
            parts["frac"] = lam["frac"] * frac_loss(out["frac"], frac)
    if name == "clam_sb" and lam["inst"] > 0:
        parts["inst"] = lam["inst"] * model.inst_loss(out, y)
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}
