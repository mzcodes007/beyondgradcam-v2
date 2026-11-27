"""Export backbone and tissue head to ONNX (artifacts/models/*.onnx). The API uses ONNX Runtime
for patch embedding when present (no torch backbone download needed). Failures are non-fatal."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from features.store import available, feat_dir
from models.backbones import load_backbone
from train.train_tissue import load_head

log = get_logger("onnx")


def export(model: torch.nn.Module, example: torch.Tensor, path: Path, names: tuple[str, str]) -> bool:
    try:
        torch.onnx.export(model, (example,), str(path), input_names=[names[0]], output_names=[names[1]],
                          dynamic_axes={names[0]: {0: "batch"}, names[1]: {0: "batch"}}, opset_version=17,
                          dynamo=False)
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {names[0]: example.numpy()})[0]
        with torch.no_grad():
            ref = model(example).numpy()
        err = float(abs(out - ref).max())
        log.info("exported %s (max abs diff vs torch %.2e)", path.name, err)
        return err < 1e-2
    except Exception as e:  # noqa: BLE001
        log.warning("ONNX export of %s failed (%s: %s) — torch path will be used", path.name, type(e).__name__, e)
        if path.exists():
            path.unlink()
        return False


def run(cfg, force: bool = False) -> dict:
    _, prim = available(cfg)
    md = resolve(cfg, "artifacts") / "models"
    md.mkdir(parents=True, exist_ok=True)
    res = {}
    head = load_head(feat_dir(cfg, prim), "cpu")
    if force or not (md / "tissue_head.onnx").exists():
        res["tissue_head"] = export(head, torch.randn(2, head.in_dim), md / "tissue_head.onnx", ("features", "logits"))
    if force or not (md / "backbone.onnx").exists():
        bb = load_backbone(prim, "cpu")
        if bb is not None:
            res["backbone"] = export(bb, torch.rand(2, 3, 224, 224), md / "backbone.onnx", ("images", "features"))
    return res


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
