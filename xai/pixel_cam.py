"""Pixel-level explanations inside one patch: GradCAM, GradCAM++, EigenCAM (pytorch-grad-cam) on
backbone + tissue head, and attention rollout of the backbone ViT."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models.backbones import Backbone
from models.tissue_head import TissueClassifier, TissueHead

PIXEL_METHODS = ["gradcam", "gradcampp", "eigencam", "rollout"]


def _vit_reshape(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[1]
    g = int(np.sqrt(n - 1)) if int(np.sqrt(n - 1)) ** 2 == n - 1 else int(np.sqrt(n))
    tokens = t[:, -g * g:]
    return tokens.reshape(t.shape[0], g, g, t.shape[2]).permute(0, 3, 1, 2)


def _norm(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a.astype(np.float32))
    r = a.max() - a.min()
    return (a - a.min()) / r if r > 0 else np.zeros_like(a)


def backbone_rollout(bb: Backbone, x: torch.Tensor) -> np.ndarray:
    """Attention rollout of the backbone ViT, CLS ††’ patch tokens, upsampled to the image size."""
    xn = (x - bb.mean) / bb.std
    attns: list[torch.Tensor] = []
    if bb.kind == "hf_vit":
        with torch.no_grad():
            attns = list(bb.model(pixel_values=xn, output_attentions=True).attentions)
    elif bb.kind == "timm_vit":
        hooks = []
        for blk in bb.model.blocks:
            blk.attn.fused_attn = False
            hooks.append(blk.attn.attn_drop.register_forward_hook(lambda m, i, o: attns.append(o.detach())))
        with torch.no_grad():
            bb.model(xn)
        for h in hooks:
            h.remove()
    else:
        return np.zeros(x.shape[-2:], np.float32)
    R = None
    for A in attns:
        A = A.mean(1)
        A = A + torch.eye(A.shape[-1], device=A.device)
        A = A / A.sum(-1, keepdim=True)
        R = A if R is None else A @ R
    cls = R[0, 0]
    n = cls.shape[0]
    g = int(np.sqrt(n - 1))
    m = cls[-g * g:].reshape(1, 1, g, g)
    return _norm(F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy())


def pixel_cams(bb: Backbone, head: TissueHead, img: np.ndarray, target: int | None = None,
               methods: list[str] | None = None) -> dict[str, np.ndarray]:
    """``img`` uint8 HWC. Returns {method: [H,W] in [0,1]} for the target tissue class
    (default: predicted class)."""
    from pytorch_grad_cam import EigenCAM, GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    methods = methods or PIXEL_METHODS
    dev = next(bb.parameters()).device
    x = torch.as_tensor(np.array(img), dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255.0
    model = TissueClassifier(bb, head).eval()
    with torch.no_grad():
        logits = model(x)
    tgt = int(logits.argmax()) if target is None else int(target)
    reshape = _vit_reshape if bb.kind in ("hf_vit", "timm_vit") else None
    out: dict[str, np.ndarray] = {}
    for name, cls in (("gradcam", GradCAM), ("gradcampp", GradCAMPlusPlus), ("eigencam", EigenCAM)):
        if name not in methods or bb.cam_layer is None:
            continue
        with cls(model=model, target_layers=[bb.cam_layer], reshape_transform=reshape) as cam:
            out[name] = _norm(cam(input_tensor=x, targets=[ClassifierOutputTarget(tgt)])[0])
    if "rollout" in methods:
        out["rollout"] = backbone_rollout(bb, x)
    out["_target"] = np.array(tgt)
    out["_probs"] = torch.softmax(logits, -1)[0].cpu().numpy()
    return out
