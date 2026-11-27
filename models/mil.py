"""MIL aggregators: ABMIL (gated), CLAM-SB, TransMIL (Nyström + PPEG). All are batched over
slides with equal bag size N=G×G and share one output contract:

``forward(H[B,N,D], P[B,N,9]) -> {"logit"[B], "attn"[B,N]|None, "Z"[B,C], ...}``
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.graph import grid_size


def proj(in_dim: int, hid: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(p))


class GatedAttention(nn.Module):
    """Ilse et al. (2018) gated attention scores (pre-softmax) for each instance."""

    def __init__(self, hid: int, attn_dim: int, p: float = 0.0):
        super().__init__()
        self.V = nn.Sequential(nn.Linear(hid, attn_dim), nn.Tanh(), nn.Dropout(p))
        self.U = nn.Sequential(nn.Linear(hid, attn_dim), nn.Sigmoid(), nn.Dropout(p))
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.w(self.V(h) * self.U(h)).squeeze(-1)


class ABMIL(nn.Module):
    name = "abmil"

    def __init__(self, in_dim: int, hid: int = 256, attn_dim: int = 128, dropout: float = 0.25, **_: object):
        super().__init__()
        self.proj = proj(in_dim, hid, dropout)
        self.attn = GatedAttention(hid, attn_dim)
        self.cls = nn.Linear(hid, 1)

    def forward(self, H: torch.Tensor, P: torch.Tensor | None = None) -> dict:
        h = self.proj(H)
        a = torch.softmax(self.attn(h), dim=1)
        Z = torch.einsum("bn,bnc->bc", a, h)
        return {"logit": self.cls(Z).squeeze(-1), "attn": a, "Z": Z, "h": h}


class CLAMSB(ABMIL):
    """CLAM single-branch (Lu et al. 2021): gated attention + instance-level clustering loss."""

    name = "clam_sb"

    def __init__(self, in_dim: int, hid: int = 256, attn_dim: int = 128, dropout: float = 0.25, k: int = 8,
                 **_: object):
        super().__init__(in_dim, hid, attn_dim, dropout)
        self.k = k
        self.inst = nn.ModuleList([nn.Linear(hid, 2) for _ in range(2)])

    def inst_loss(self, out: dict, y: torch.Tensor) -> torch.Tensor:
        h, a = out["h"], out["attn"]
        k = min(self.k, a.shape[1] // 2)
        losses = []
        for b in range(h.shape[0]):
            yb = int(y[b].item())
            top = a[b].topk(k).indices
            bot = (-a[b]).topk(k).indices
            # in-class branch: top-k are positive, bottom-k negative
            x = torch.cat([h[b, top], h[b, bot]])
            t = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
            losses.append(F.cross_entropy(self.inst[yb](x), t))
            # out-of-class branch: top-k of the other class's classifier are negatives
            losses.append(F.cross_entropy(self.inst[1 - yb](h[b, top]), torch.zeros(k, dtype=torch.long,
                                                                                     device=h.device)) * 0.5)
        return torch.stack(losses).mean()


# ----------------------------------------------------------------------------- TransMIL
def _pinv(x: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Iterative Moore–Penrose pseudo-inverse used by Nyströmformer."""
    abs_x = x.abs()
    z = x.transpose(-1, -2) / (abs_x.sum(-1).amax() * abs_x.sum(-2).amax())
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * eye - xz @ (15 * eye - xz @ (7 * eye - xz)))
    return z


class NystromAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, landmarks: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.m = landmarks or dim // 2
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, n, _ = x.shape
        m = min(self.m, n)
        pad = (m - n % m) % m
        if pad:
            x = F.pad(x, (0, 0, pad, 0))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, -1, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        q = q * self.dh ** -0.5
        L = q.shape[2] // m
        q_l = q.reshape(B, self.h, m, L, self.dh).mean(3)
        k_l = k.reshape(B, self.h, m, L, self.dh).mean(3)
        k1 = torch.softmax(q @ k_l.transpose(-1, -2), -1)
        k2 = torch.softmax(q_l @ k_l.transpose(-1, -2), -1)
        k3 = torch.softmax(q_l @ k.transpose(-1, -2), -1)
        k2i = _pinv(k2)
        o = (k1 @ k2i) @ (k3 @ v)
        o = o.transpose(1, 2).reshape(B, -1, self.h * self.dh)[:, pad:]
        attn = None
        if return_attn:
            attn = ((k1 @ k2i) @ k3)[:, :, pad:, pad:]
        return self.out(o), attn


class TransLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim, heads)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        o, a = self.attn(self.norm(x), return_attn)
        return x + o, a


class PPEG(nn.Module):
    """Pyramid position encoding generator on the G×G grid (Shao et al. 2021)."""

    def __init__(self, dim: int):
        super().__init__()
        self.p7 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.p5 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.p3 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor, G: int) -> torch.Tensor:
        cls, tok = x[:, :1], x[:, 1:]
        B, N, C = tok.shape
        f = tok.transpose(1, 2).reshape(B, C, G, G)
        f = f + self.p7(f) + self.p5(f) + self.p3(f)
        return torch.cat([cls, f.flatten(2).transpose(1, 2)], 1)


class TransMIL(nn.Module):
    name = "transmil"

    def __init__(self, in_dim: int, hid: int = 256, dropout: float = 0.25, heads: int = 8, **_: object):
        super().__init__()
        self.proj = proj(in_dim, hid, dropout)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hid) * 0.02)
        self.l1, self.l2 = TransLayer(hid, heads), TransLayer(hid, heads)
        self.ppeg = PPEG(hid)
        self.norm = nn.LayerNorm(hid)
        self.cls = nn.Linear(hid, 1)

    def forward(self, H: torch.Tensor, P: torch.Tensor | None = None, return_attn: bool = False) -> dict:
        G = grid_size(H.shape[1])
        h = self.proj(H)
        x = torch.cat([self.cls_token.expand(h.shape[0], -1, -1), h], 1)
        x, a1 = self.l1(x, return_attn)
        x = self.ppeg(x, G)
        x, a2 = self.l2(x, return_attn)
        Z = self.norm(x)[:, 0]
        out = {"logit": self.cls(Z).squeeze(-1), "attn": None, "Z": Z, "h": h}
        if return_attn:
            out["layer_attn"] = [a1, a2]
        return out


def attention_rollout(layer_attn: list[torch.Tensor]) -> torch.Tensor:
    """Abnar & Zuidema rollout over layers; returns CLS→patch relevance ``[B,N]``."""
    R = None
    for A in layer_attn:
        A = A.mean(1)
        A = A + torch.eye(A.shape[-1], device=A.device)
        A = A / A.sum(-1, keepdim=True)
        R = A if R is None else A @ R
    assert R is not None
    return R[:, 0, 1:]


def build_model(name: str, in_dim: int, cfg, ablation: str | None = None) -> nn.Module:
    m = cfg.mil
    kw = {"hid": m.hidden, "attn_dim": m.attn_dim, "dropout": m.dropout}
    if name == "abmil":
        return ABMIL(in_dim, **kw)
    if name == "clam_sb":
        return CLAMSB(in_dim, k=m.clam_k, **kw)
    if name == "transmil":
        return TransMIL(in_dim, **kw)
    if name == "morphsal":
        from models.morphsal import MorphSalMIL

        flags = {"use_graph": ablation != "no_graph", "use_prior": ablation != "no_prior",
                 "use_concept": ablation != "no_concept", "gate": "const" if ablation == "const_gate" else "js"}
        return MorphSalMIL(in_dim, tau_init=m.tau_init, n_layers=m.gat_layers, residual_dim=m.residual_dim,
                           **kw, **flags)
    raise KeyError(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

