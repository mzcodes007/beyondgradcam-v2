"""Render mosaics, tissue maps and saliency overlays to images."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image

from core.tissue import CLASSES

# Colour-blind-aware tissue palette (Okabe–Ito based + 2 neutrals). Shared with the web app.
TISSUE_COLORS: dict[str, str] = {
    "ADI": "#F0E442", "BACK": "#F5F5F5", "DEB": "#999999", "LYM": "#0072B2", "MUC": "#56B4E9",
    "MUS": "#CC79A7", "NORM": "#009E73", "STR": "#E69F00", "TUM": "#D55E00",
}


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


@lru_cache(maxsize=4096)
def _patch(path: str, px: int) -> Image.Image:
    return Image.open(path).convert("RGB").resize((px, px), Image.BILINEAR)


def render_mosaic(slide: dict, index: pd.DataFrame, cell_px: int = 64) -> Image.Image:
    """Tile the slide's real patches into one image (G*cell_px square)."""
    G = slide["grid"]
    paths = index.set_index("patch_id").path if "patch_id" in index.columns else index.path
    img = Image.new("RGB", (G * cell_px, G * cell_px))
    ids = np.asarray(slide["patch_ids"])
    for r in range(G):
        for c in range(G):
            img.paste(_patch(str(paths.loc[int(ids[r, c])]), cell_px), (c * cell_px, r * cell_px))
    return img


def tissue_rgb(tmap: np.ndarray) -> np.ndarray:
    lut = np.array([hex_rgb(TISSUE_COLORS[c]) for c in CLASSES], dtype=np.uint8)
    return lut[np.asarray(tmap)]


def colormap_rgba(s: np.ndarray, cmap: str = "inferno", alpha: float = 0.6) -> np.ndarray:
    import matplotlib

    s = np.asarray(s, dtype=float)
    rng = s.max() - s.min()
    s = (s - s.min()) / rng if rng > 0 else np.zeros_like(s)
    rgba = matplotlib.colormaps[cmap](s)
    rgba[..., 3] = alpha * (0.15 + 0.85 * s)
    return (rgba * 255).astype(np.uint8)


def overlay(base: Image.Image, s: np.ndarray, cmap: str = "inferno", alpha: float = 0.6) -> Image.Image:
    heat = Image.fromarray(colormap_rgba(s, cmap, alpha), "RGBA").resize(base.size, Image.BILINEAR)
    out = base.convert("RGBA")
    out.alpha_composite(heat)
    return out.convert("RGB")
