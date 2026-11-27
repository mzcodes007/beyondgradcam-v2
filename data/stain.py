"""Stain handling: Macenko normalisation, HED jitter, and the image perturbations used for
robustness and OOD tests. All perturbations are deterministic given ``seed``."""
from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from skimage.color import hed2rgb, rgb2hed

from core.log import get_logger

log = get_logger("stain")


def hed_jitter(img: np.ndarray, sigma: float, rng: np.random.Generator, bias: float | None = None) -> np.ndarray:
    """Per-channel HED jitter (Tellez et al.): hed * (1 + a) + b, a,b ~ N(0, sigma)."""
    hed = rgb2hed(img.astype(np.float64) / 255.0)
    a = rng.normal(0, sigma, 3)
    b = rng.normal(0, sigma, 3) if bias is None else np.full(3, bias) * rng.choice([-1, 1], 3)
    hed = hed * (1 + a) + b * np.abs(hed).max(axis=(0, 1), keepdims=True)[0, 0]
    rgb = hed2rgb(hed)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _pen(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    col = [(20, 120, 40), (20, 40, 160), (15, 15, 15)][int(rng.integers(0, 3))]
    for _ in range(int(rng.integers(2, 5))):
        pts = [tuple(rng.uniform(0, [w, h])) for _ in range(4)]
        d.line(pts, fill=col, width=int(rng.integers(10, 22)), joint="curve")
    return img


def _ihc_like(img: Image.Image) -> Image.Image:
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    brown = np.array([0.55, 0.35, 0.15])  # DAB-like
    blue = np.array([0.45, 0.55, 0.85])   # haematoxylin counterstain
    rgb = g[..., None] * (0.35 + 0.65 * blue) + (1 - g[..., None]) * brown
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def perturb(img: Image.Image, variant: str, seed: int) -> Image.Image:
    """Apply a named perturbation. Variants: hed002/hed005/hed010, blur, jpeg, ood_*."""
    rng = np.random.default_rng(seed)
    if variant.startswith("hed"):
        sigma = int(variant[3:]) / 100.0
        return Image.fromarray(hed_jitter(np.asarray(img), sigma, rng))
    if variant == "blur":
        return img.filter(ImageFilter.GaussianBlur(1.0))
    if variant == "jpeg":
        return _jpeg(img, 30)
    if variant == "ood_blur":
        return img.filter(ImageFilter.GaussianBlur(4.0))
    if variant == "ood_jpeg10":
        return _jpeg(img, 10)
    if variant == "ood_pen":
        return _pen(img, rng)
    if variant == "ood_gray":
        return _ihc_like(img)
    if variant == "ood_stain":
        return Image.fromarray(hed_jitter(np.asarray(img), 0.3, rng, bias=0.3))
    raise ValueError(f"unknown variant {variant}")


class Macenko:
    """Macenko normaliser (torchstain) fitted on a reference patch; falls back to identity."""

    def __init__(self, reference: Image.Image | None):
        self.norm: Callable | None = None
        if reference is None:
            return
        try:
            import torch
            import torchstain

            n = torchstain.normalizers.MacenkoNormalizer(backend="torch")
            n.fit(torch.from_numpy(np.asarray(reference.convert("RGB"))).permute(2, 0, 1).float())
            self.norm = n
            self._torch = torch
        except Exception as e:  # noqa: BLE001 - optional dependency
            log.warning("Macenko normalisation unavailable (%s); continuing without it.", e)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.norm is None:
            return img
        try:
            t = self._torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float()
            out, _, _ = self.norm.normalize(I=t, stains=False)
            return Image.fromarray(out.numpy().astype(np.uint8))
        except Exception:  # background / low-tissue patches: leave unchanged
            return img
