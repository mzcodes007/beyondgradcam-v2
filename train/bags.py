"""Bags of cached features for a mosaic split, held on-device for fast batched training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from core.config import resolve
from data.mosaic import load_jsonl
from features.store import feat_dir, softmax


@dataclass
class BagSet:
    slides: list[dict]
    feats: torch.Tensor      # [n_patches, D] (source feature matrix)
    probs: torch.Tensor      # [n_patches, 9] tissue-head probabilities
    ids: torch.Tensor        # [S, N] patch ids per slide
    y: torch.Tensor          # [S]
    frac: torch.Tensor       # [S]
    comp: torch.Tensor       # [S, 9]
    tmap: np.ndarray         # [S, G, G] ground-truth tissue maps
    G: int

    def __len__(self) -> int:
        return len(self.slides)

    def batch(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        pid = self.ids[idx]
        H = self.feats[pid].float()
        P = self.probs[pid].float()
        return H, P

    @property
    def device(self) -> torch.device:
        return self.feats.device

    def index_of(self, slide_id: str) -> int:
        return next(i for i, s in enumerate(self.slides) if s["id"] == slide_id)


def load_bagset(cfg, feat_key: str, split: str, device: str = "cpu", variant: str | None = None,
                slides: list[dict] | None = None) -> BagSet:
    """``feat_key`` = feature directory name (backbone, or ``{backbone}_nomacenko``)."""
    work = resolve(cfg, "work")
    slides = slides if slides is not None else load_jsonl(work / "mosaics" / f"{split}.jsonl")
    source = slides[0]["source"]
    fd = feat_dir(cfg, feat_key)
    fname = f"{source}__{variant}" if variant else source
    feats = torch.as_tensor(np.load(fd / f"{fname}.npy"), device=device)
    probs = torch.as_tensor(softmax(np.load(fd / f"logits_{fname}.npy")), device=device)
    G = slides[0]["grid"]
    return BagSet(
        slides=slides, feats=feats, probs=probs,
        ids=torch.as_tensor(np.array([np.asarray(s["patch_ids"]).ravel() for s in slides]), device=device),
        y=torch.as_tensor([s["label"] for s in slides], device=device),
        frac=torch.as_tensor([s["tumor_fraction"] for s in slides], dtype=torch.float32, device=device),
        comp=torch.as_tensor([s["composition"] for s in slides], dtype=torch.float32, device=device),
        tmap=np.array([s["tissue_map"] for s in slides]), G=G)
