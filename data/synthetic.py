"""Synthetic H&E-like patches for the smoke test (no real data). Results from these are SMOKE."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.config import resolve
from core.log import get_logger
from core.tissue import CLASSES

log = get_logger("synthetic")

# (background RGB, blob RGB, blob count, blob radius, texture kind)
_STYLE = {
    "ADI": ((245, 240, 245), (215, 170, 200), 12, 30, "rings"),
    "BACK": ((250, 250, 250), (235, 235, 238), 2, 10, "plain"),
    "DEB": ((225, 150, 180), (150, 70, 130), 60, 4, "speckle"),
    "LYM": ((210, 170, 210), (60, 40, 140), 220, 5, "speckle"),
    "MUC": ((200, 200, 225), (170, 170, 215), 10, 25, "plain"),
    "MUS": ((230, 120, 160), (190, 80, 130), 30, 6, "stripes"),
    "NORM": ((235, 190, 215), (110, 60, 150), 8, 22, "rings"),
    "STR": ((240, 160, 190), (200, 110, 160), 40, 5, "stripes"),
    "TUM": ((180, 110, 175), (80, 30, 120), 90, 9, "speckle"),
}


def make_patch(cls: str, rng: np.random.Generator, size: int = 224) -> Image.Image:
    bg, fg, n, r, kind = _STYLE[cls]
    jitter = rng.normal(0, 8, 3)
    img = Image.new("RGB", (size, size), tuple(int(np.clip(b + j, 0, 255)) for b, j in zip(bg, jitter)))
    d = ImageDraw.Draw(img)
    for _ in range(int(n * rng.uniform(0.7, 1.3))):
        x, y = rng.uniform(0, size, 2)
        rr = r * rng.uniform(0.6, 1.4)
        col = tuple(int(np.clip(c + rng.normal(0, 12), 0, 255)) for c in fg)
        if kind == "stripes":
            ang = rng.uniform(-0.4, 0.4)
            d.line([(x - 40, y - 40 * ang), (x + 40, y + 40 * ang)], fill=col, width=max(1, int(rr / 2)))
        elif kind == "rings":
            d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=col, width=3)
        else:
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col)
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32)
    arr += rng.normal(0, 6, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def generate(cfg) -> None:
    """Write synthetic NCT-CRC-HE-100K / CRC-VAL-HE-7K look-alikes under ``paths.data_root``."""
    root = resolve(cfg, "data_root")
    plan = {"NCT-CRC-HE-100K": int(cfg.data.synthetic_train), "CRC-VAL-HE-7K": int(cfg.data.synthetic_test)}
    rng = np.random.default_rng(cfg.seed)
    for name, total in plan.items():
        per = total // len(CLASSES)
        for c in CLASSES:
            d = root / name / c
            d.mkdir(parents=True, exist_ok=True)
            have = len(list(d.glob("*.png")))
            for i in range(have, per):
                make_patch(c, rng, cfg.data.image_size).save(d / f"{c}-{name[:3]}-{i:05d}.png")
    log.info("synthetic data ready under %s", root)
