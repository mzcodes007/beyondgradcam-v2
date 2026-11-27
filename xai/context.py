"""Shared loading for XAI/trust/demo stages: primary models, test bags, benign baseline, temperatures."""
from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import torch

from core.config import resolve
from features.store import available, feat_dir
from train.bags import BagSet, load_bagset
from train.train_mil import RunSpec, load_model
from train.train_tissue import load_head
from xai.slide_methods import Baseline


def dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_baseline(cfg, feat_key: str, device: str) -> Baseline:
    """Benign-mean embedding over all patches of benign training mosaics, and p = head(μ)."""
    path = resolve(cfg, "work") / "xai" / f"baseline_{feat_key}.pt"
    if path.exists():
        d = torch.load(path, map_location=device)
        return Baseline(d["h"], d["p"])
    tr = load_bagset(cfg, feat_key, "train", "cpu")
    ids = tr.ids[tr.y == 0].reshape(-1).unique()
    h = tr.feats[ids].float().mean(0)
    head = load_head(feat_dir(cfg, feat_key), "cpu")
    with torch.no_grad():
        p = torch.softmax(head(h[None]), -1)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"h": h, "p": p}, path)
    return Baseline(h.to(device), p.to(device))


def temperature(cfg, spec: RunSpec) -> float:
    f = spec.dir(cfg) / "calib.json"
    return float(json.loads(f.read_text())["T"]) if f.exists() else 1.0


class Ctx:
    """Lazily loaded primary-backbone context (seed = first seed)."""

    def __init__(self, cfg, device: str | None = None):
        self.cfg = cfg
        self.device = device or dev()
        self.backbones, self.prim = available(cfg)
        self.seed0 = int(cfg.mil.seeds[0])

    def spec(self, model: str, seed: int | None = None, backbone: str | None = None,
             ablation: str | None = None) -> RunSpec:
        return RunSpec(backbone or self.prim, model, seed if seed is not None else self.seed0, ablation)

    @cached_property
    def models(self) -> dict[str, torch.nn.Module]:
        out = {}
        for m in ("abmil", "transmil", "morphsal", "clam_sb"):
            s = self.spec(m)
            if (s.dir(self.cfg) / "model.pt").exists():
                out[m] = load_model(self.cfg, s, self.device)
        return out

    @cached_property
    def test(self) -> BagSet:
        return load_bagset(self.cfg, self.prim, "test", self.device)

    def test_variant(self, variant: str) -> BagSet | None:
        f = feat_dir(self.cfg, self.prim) / f"logits_val7k__{variant}.npy"
        if not f.exists():
            return None
        return load_bagset(self.cfg, self.prim, "test", self.device, variant=variant, slides=self.test.slides)

    @cached_property
    def base(self) -> Baseline:
        return compute_baseline(self.cfg, self.prim, self.device)

    def cancer_idx(self, limit: int | None = None) -> np.ndarray:
        idx = np.flatnonzero(self.test.y.cpu().numpy() == 1)
        return idx[:limit] if limit else idx
