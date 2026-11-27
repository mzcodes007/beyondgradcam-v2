"""Backbone registry. Every backbone exposes ``embed(images[B,3,H,W] in [0,1]) -> [B,D]``.

Loading failures (no internet, gated model) return ``None`` with a warning; the pipeline skips
that backbone instead of crashing.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from core.log import get_logger

log = get_logger("backbones")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BackboneSpec:
    key: str
    source: str
    dim: int
    note: str


SPECS: dict[str, BackboneSpec] = {
    "vits_in": BackboneSpec("vits_in", "timm vit_small_patch16_224.augreg_in21k_ft_in1k", 384, "M1 baseline (ImageNet)"),
    "phikon": BackboneSpec("phikon", "HF owkin/phikon", 768, "ViT-B/16 iBOT on TCGA (default)"),
    "phikon_v2": BackboneSpec("phikon_v2", "HF owkin/phikon-v2", 1024, "ViT-L DINOv2 (full budget)"),
    "hoptimus0": BackboneSpec("hoptimus0", "timm hf-hub:bioptimus/H-optimus-0", 1536, "ViT-g (optional)"),
    "toy": BackboneSpec("toy", "random-init CNN (smoke only)", 64, "offline smoke fallback"),
}


class Backbone(nn.Module):
    """Wraps a model + normalisation. ``vit`` / ``cam_layer`` / ``kind`` support pixel-level XAI."""

    def __init__(self, key: str, model: nn.Module, dim: int, mean, std,
                 forward_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor], kind: str,
                 cam_layer: nn.Module | None = None):
        super().__init__()
        self.key, self.model, self.dim, self.kind = key, model, dim, kind
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self._fwd = forward_fn
        self.cam_layer = cam_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fwd(self.model, (x - self.mean) / self.std)

    @torch.inference_mode()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class ToyCNN(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, dim, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        for p in self.net.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _hf_cls(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(pixel_values=x).last_hidden_state[:, 0]


def load_backbone(key: str, device: str = "cpu") -> Backbone | None:
    """Instantiate a backbone or return None (with a warning) if it cannot be loaded."""
    try:
        if key == "vits_in":
            import timm

            m = timm.create_model("vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0)
            cfg = m.pretrained_cfg
            bb = Backbone(key, m, 384, cfg.get("mean", IMAGENET_MEAN), cfg.get("std", IMAGENET_STD),
                          lambda mm, x: mm(x), "timm_vit", m.blocks[-1].norm1)
        elif key in ("phikon", "phikon_v2"):
            from transformers import AutoModel

            repo = "owkin/phikon" if key == "phikon" else "owkin/phikon-v2"
            kw = {"add_pooling_layer": False} if key == "phikon" else {}
            m = AutoModel.from_pretrained(repo, attn_implementation="eager", **kw)
            layer = m.encoder.layer[-1]
            cam = getattr(layer, "layernorm_before", None) or getattr(layer, "norm1", None)
            bb = Backbone(key, m, SPECS[key].dim, IMAGENET_MEAN, IMAGENET_STD, _hf_cls, "hf_vit", cam)
        elif key == "hoptimus0":
            import timm

            m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                                  dynamic_img_size=False)
            bb = Backbone(key, m, 1536, (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517),
                          lambda mm, x: mm(x), "timm_vit", m.blocks[-1].norm1)
        elif key == "toy":
            bb = Backbone(key, ToyCNN(64), 64, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), lambda mm, x: mm(x), "cnn",
                          None)
            bb.cam_layer = bb.model.net[4]
        else:
            raise KeyError(f"unknown backbone {key}")
    except Exception as e:  # noqa: BLE001
        log.warning("Backbone '%s' could not be loaded (%s: %s) — skipping it.", key, type(e).__name__, e)
        return None
    return bb.eval().to(device)
