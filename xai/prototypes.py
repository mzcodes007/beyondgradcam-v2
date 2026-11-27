"""Prototype evidence ("this looks like that"): nearest training patches in L2-normalised
feature space. FAISS IndexFlatIP when available, exact NumPy search otherwise (same result)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.log import get_logger

log = get_logger("prototypes")


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


class ProtoIndex:
    def __init__(self, feats: np.ndarray, meta: pd.DataFrame):
        self.feats = l2n(feats)
        self.meta = meta.reset_index(drop=True)
        self.index = None
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.feats.shape[1])
            self.index.add(self.feats)
        except ImportError:
            log.info("faiss not installed; using exact NumPy search")

    def search(self, q: np.ndarray, k: int = 6) -> tuple[np.ndarray, np.ndarray]:
        q = l2n(np.atleast_2d(q))
        if self.index is not None:
            sim, idx = self.index.search(q, k)
            return sim, idx
        sims = q @ self.feats.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, 1), idx

    def neighbours(self, q: np.ndarray, k: int = 6) -> list[list[dict]]:
        sim, idx = self.search(q, k)
        return [[{"proto": int(j), "cls": str(self.meta.cls[j]), "similarity": float(s),
                  "thumb": str(self.meta.thumb[j])} for s, j in zip(srow, irow)] for srow, irow in zip(sim, idx)]

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "proto_feats.npy", self.feats.astype(np.float16))
        self.meta.to_parquet(d / "proto_meta.parquet")
        if self.index is not None:
            import faiss

            faiss.write_index(self.index, str(d / "faiss_proto.index"))

    @classmethod
    def load(cls, d: Path) -> "ProtoIndex":
        return cls(np.load(d / "proto_feats.npy").astype(np.float32), pd.read_parquet(d / "proto_meta.parquet"))
