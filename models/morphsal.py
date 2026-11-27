"""MorphSal-MIL (ours): morphology-gated graph-attention MIL with a hybrid concept bottleneck.

1. 8-neighbour grid graph; edge gate g_ij = exp(-JS(p_i, p_j) / τ) from tissue-head
   distributions (τ learnable) so messages flow within tissue regions, damped across boundaries.
2. Two GAT layers whose attention coefficients are multiplied by the gate (renormalised).
3. Gated attention pooling with a morphology prior: logit_i = wᵀ(tanh(Vz)⊙σ(Uz)) + β·W_p p_i.
4. Concept bottleneck: c = σ(C Z) ∈ [0,1]^9 (supervised by slide composition), residual r ∈ ℝ^16,
   cancer logit y = h([c; r]). Extra heads: tumor fraction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.graph import grid_size, neighbour_table
from models.mil import GatedAttention, proj

EPS = 1e-6


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen–Shannon divergence along the last dim (natural log, in [0, ln 2])."""
    p = p.clamp_min(EPS)
    q = q.clamp_min(EPS)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p / m).log()).sum(-1) + 0.5 * (q * (q / m).log()).sum(-1)


class GatedGATLayer(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Linear(dim, 1, bias=False)
        self.a_dst = nn.Linear(dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        B, N, C = h.shape
        Wh = self.W(h)
        nb = Wh[:, nbr.reshape(-1)].view(B, N, 9, C)
        e = F.leaky_relu(self.a_src(Wh) + self.a_dst(nb).squeeze(-1), 0.2)  # [B,N,9]
        e = e.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(e, -1) * gate
        alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(EPS)
        msg = torch.einsum("bnk,bnkc->bnc", alpha, nb)
        return self.norm(h + self.drop(F.elu(msg)))


class MorphSalMIL(nn.Module):
    name = "morphsal"

    def __init__(self, in_dim: int, hid: int = 256, attn_dim: int = 128, dropout: float = 0.25,
                 tau_init: float = 0.2, n_layers: int = 2, residual_dim: int = 16, n_concepts: int = 9,
                 use_graph: bool = True, use_prior: bool = True, use_concept: bool = True, gate: str = "js"):
        super().__init__()
        self.use_graph, self.use_prior, self.use_concept, self.gate_mode = use_graph, use_prior, use_concept, gate
        self.proj = proj(in_dim, hid, dropout)
        self.log_tau = nn.Parameter(torch.tensor(float(tau_init)).log())
        self.layers = nn.ModuleList([GatedGATLayer(hid, dropout) for _ in range(n_layers)]) if use_graph else None
        self.attn = GatedAttention(hid, attn_dim)
        self.Wp = nn.Linear(n_concepts, 1, bias=False)
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.concept = nn.Linear(hid, n_concepts)
        self.residual = nn.Linear(hid, residual_dim)
        self.head = nn.Linear(n_concepts + residual_dim, 1) if use_concept else nn.Linear(hid, 1)
        self.frac = nn.Linear(hid, 1)

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def edge_gate(self, P: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gate ``[B,N,9]`` (self column = 1) plus neighbour table and mask for grid size of P."""
        G = grid_size(P.shape[1])
        nbr, mask = neighbour_table(G, P.device)
        if self.gate_mode == "const":
            g = mask.float().expand(P.shape[0], -1, -1)
        else:
            js = js_divergence(P.unsqueeze(2), P[:, nbr.reshape(-1)].view(P.shape[0], P.shape[1], 9, -1))
            g = torch.exp(-js / self.tau) * mask
        return g, nbr, mask

    def forward(self, H: torch.Tensor, P: torch.Tensor) -> dict:
        h = self.proj(H)
        gate, nbr, mask = self.edge_gate(P)
        z = h
        if self.layers is not None:
            for layer in self.layers:
                z = layer(z, nbr, mask, gate)
        logits = self.attn(z)
        if self.use_prior:
            logits = logits + self.beta * self.Wp(P.float()).squeeze(-1)
        a = torch.softmax(logits, 1)
        Z = torch.einsum("bn,bnc->bc", a, z)
        c = torch.sigmoid(self.concept(Z))
        if self.use_concept:
            y = self.head(torch.cat([c, self.residual(Z)], -1)).squeeze(-1)
        else:
            y = self.head(Z).squeeze(-1)
        return {"logit": y, "attn": a, "Z": Z, "h": z, "concepts": c, "concept_logits": self.concept(Z),
                "frac": torch.sigmoid(self.frac(Z)).squeeze(-1), "gate": gate}


def morphsal_map(attn: torch.Tensor, gate: torch.Tensor, steps: int = 2) -> torch.Tensor:
    """MorphSal saliency = attention ⊙ boundary-aware smoothing of attention.

    Smoothing diffuses attention along gated edges only (within tissue regions), so the product
    keeps peaks that are supported by their own region and suppresses leakage across boundaries.
    """
    G = grid_size(attn.shape[1])
    nbr, mask = neighbour_table(G, attn.device)
    g = gate.clone()
    g[..., 0] = 0  # exclude self from neighbour sum
    s = attn
    for _ in range(steps):
        nb = s[:, nbr.reshape(-1)].view(s.shape[0], s.shape[1], 9)
        s = (s + (g * nb).sum(-1)) / (1 + g.sum(-1))
    m = attn * s
    return m / m.amax(1, keepdim=True).clamp_min(EPS)
