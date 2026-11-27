"""Tissue head on frozen embeddings → 9 tissue classes (the morphology prior p_i)."""
from __future__ import annotations

import torch
import torch.nn as nn


class TissueHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 9, kind: str = "linear", hidden: int = 512):
        super().__init__()
        self.kind, self.in_dim, self.hidden = kind, in_dim, hidden
        if kind == "linear":
            self.net: nn.Module = nn.Linear(in_dim, n_classes)
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(hidden, n_classes))
        else:
            raise ValueError(kind)
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def set_norm(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.mu.copy_(mu)
        self.sd.copy_(sd.clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x.float() - self.mu) / self.sd)

    def config(self) -> dict:
        return {"in_dim": self.in_dim, "kind": self.kind, "hidden": self.hidden}


class TissueClassifier(nn.Module):
    """Backbone + tissue head as one image → 9-class-logit model (for pixel-level CAMs)."""

    def __init__(self, backbone: nn.Module, head: TissueHead):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
