"""Torch datasets over the patch index (images) and over cached features (bags)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.stain import Macenko, perturb


def stable_seed(*parts: object) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class PatchDataset(Dataset):
    """Returns (float tensor CHW in [0,1], patch_id). Optional variant perturbation + Macenko."""

    def __init__(self, index: pd.DataFrame, size: int = 224, variant: str | None = None,
                 macenko: Macenko | None = None, seed: int = 42):
        self.paths = index["path"].tolist()
        self.ids = index["patch_id"].to_numpy()
        self.size, self.variant, self.macenko, self.seed = size, variant, macenko, seed

    def __len__(self) -> int:
        return len(self.paths)

    def load(self, i: int) -> Image.Image:
        img = Image.open(self.paths[i]).convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        if self.variant:
            img = perturb(img, self.variant, stable_seed(self.seed, self.variant, int(self.ids[i])))
        if self.macenko is not None:
            img = self.macenko(img)
        return img

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        arr = np.asarray(self.load(i), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), int(self.ids[i])
