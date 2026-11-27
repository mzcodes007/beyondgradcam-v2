"""Run each backbone once over all patches and cache float16 embeddings.

Outputs ``{work}/features/{backbone}/{split}.npy`` (memmap-able, float16). Images are decoded once
per split and fed to every backbone that still needs that split. Perturbed copies of the external
test set (``val7k__{variant}.npy``) are extracted for the primary backbone; an extra no-Macenko
copy supports the "Macenko off" ablation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger, timed
from core.provenance import dump_json
from data.datasets import PatchDataset
from data.stain import Macenko
from models.backbones import Backbone, load_backbone

log = get_logger("extract")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def extract_multi(targets: list[tuple[Backbone, Path]], index: pd.DataFrame, cfg, variant: str | None,
                  macenko: Macenko | None) -> None:
    """One pass over the images, writing one feature file per (backbone, out path)."""
    targets = [(bb, out) for bb, out in targets if not out.exists()]
    if not targets:
        return
    ds = PatchDataset(index, cfg.data.image_size, variant, macenko, cfg.seed)
    nw = int(cfg.data.num_workers)
    dl = DataLoader(ds, batch_size=cfg.features.batch_size, num_workers=nw, pin_memory=torch.cuda.is_available(),
                    prefetch_factor=4 if nw > 0 else None)
    # In-memory float16 buffers (≈150 MB per backbone for 100K×768), saved atomically at the end.
    bufs = [np.zeros((len(ds), bb.dim), dtype=np.float16) for bb, _ in targets]
    dev = torch.device(device())
    amp = bool(cfg.features.fp16) and dev.type == "cuda"
    i = 0
    with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            for k, (bb, _) in enumerate(targets):
                bufs[k][i:i + len(x)] = bb(x).float().cpu().numpy().astype(np.float16)
            i += len(x)
    for (_, out), buf in zip(targets, bufs):
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".partial.npy")
        np.save(tmp, buf)
        tmp.replace(out)


def reference_patch(index: pd.DataFrame) -> Image.Image:
    """Deterministic Macenko target: the first NORM patch of the train index."""
    return Image.open(index[index.cls == "NORM"].path.iloc[0]).convert("RGB")


def run(cfg, force: bool = False) -> list[str]:
    work = resolve(cfg, "work")
    froot = work / "features"
    idx = {"nct100k": pd.read_parquet(work / "index_nct100k.parquet"),
           "val7k": pd.read_parquet(work / "index_val7k.parquet")}
    mac = Macenko(reference_patch(idx["nct100k"])) if cfg.stain.macenko else None
    prim = cfg.features.primary
    if force:
        for f in froot.glob("*/*.npy"):
            f.unlink()

    def needed(key: str) -> list[Path]:
        p = [froot / key / "nct100k.npy", froot / key / "val7k.npy"]
        if key == prim:
            p += [froot / key / f"val7k__{v}.npy" for v in cfg.features.variants]
            if cfg.features.extra_no_macenko and cfg.stain.macenko:
                p += [froot / f"{key}_nomacenko" / f"{s}.npy" for s in idx]
        return p

    todo = [k for k in cfg.features.backbones if not all(p.exists() for p in needed(k))]
    done = [k for k in cfg.features.backbones if k not in todo]
    loaded: dict[str, Backbone] = {}
    for k in todo:
        bb = load_backbone(k, device())
        if bb is not None:
            loaded[k] = bb
            dump_json(froot / k / "meta.json", {"backbone": k, "dim": bb.dim, "macenko": bool(mac and mac.norm)})
    if loaded:
        for split, df in idx.items():
            with timed(log, f"{split}: {len(df)} patches → {list(loaded)}"):
                extract_multi([(bb, froot / k / f"{split}.npy") for k, bb in loaded.items()], df, cfg, None, mac)
        if prim in loaded:
            bb = loaded[prim]
            for v in cfg.features.variants:
                with timed(log, f"val7k variant {v} → {prim}"):
                    extract_multi([(bb, froot / prim / f"val7k__{v}.npy")], idx["val7k"], cfg, v, mac)
            if cfg.features.extra_no_macenko and cfg.stain.macenko:
                for split, df in idx.items():
                    with timed(log, f"{split} without Macenko → {prim}"):
                        extract_multi([(bb, froot / f"{prim}_nomacenko" / f"{split}.npy")], df, cfg, None, None)
        done += list(loaded)
    loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not done and cfg.is_smoke:
        log.warning("No pretrained backbone available offline; smoke run falls back to the random 'toy' CNN.")
        cfg.features.backbones, cfg.features.primary, cfg.mil.baseline_backbone = ["toy"], "toy", "toy"
        return run(cfg, force)
    if not done:
        raise RuntimeError("No backbone could be loaded. On Kaggle enable Settings → Internet.")
    primary = prim if prim in done else done[-1]
    if primary != prim:
        log.warning("Primary backbone '%s' unavailable; using '%s' as primary.", prim, primary)
    dump_json(froot / "available.json", {"backbones": done, "primary": primary})
    return done


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
