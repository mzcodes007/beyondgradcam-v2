"""Run each backbone once over all patches and cache float16 embeddings.

Outputs ``{work}/features/{backbone}/{split}.npy`` (memmap-able) and ``index.parquet``.
Perturbed copies of the external test set (``val7k__{variant}.npy``) are extracted for the
primary backbone; an extra no-Macenko copy supports the "Macenko off" ablation.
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
from models.backbones import load_backbone

log = get_logger("extract")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def extract_split(bb, index: pd.DataFrame, out: Path, cfg, variant: str | None, macenko: Macenko | None) -> None:
    ds = PatchDataset(index, cfg.data.image_size, variant, macenko, cfg.seed)
    dl = DataLoader(ds, batch_size=cfg.features.batch_size, num_workers=cfg.data.num_workers,
                    pin_memory=torch.cuda.is_available(), persistent_workers=False)
    tmp = out.with_suffix(".partial.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ds), bb.dim))
    dev = next(bb.parameters()).device
    use_amp = bool(cfg.features.fp16) and dev.type == "cuda"
    i = 0
    with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
        for x, ids in dl:
            f = bb(x.to(dev, non_blocking=True)).float().cpu().numpy()
            arr[i:i + len(f)] = f.astype(np.float16)
            i += len(f)
    arr.flush()
    del arr
    tmp.replace(out)


def reference_patch(index: pd.DataFrame) -> Image.Image:
    """Deterministic Macenko target: the first NORM patch of the train index."""
    return Image.open(index[index.cls == "NORM"].path.iloc[0]).convert("RGB")


def run(cfg, force: bool = False) -> list[str]:
    work = resolve(cfg, "work")
    idx = {"nct100k": pd.read_parquet(work / "index_nct100k.parquet"),
           "val7k": pd.read_parquet(work / "index_val7k.parquet")}
    mac = Macenko(reference_patch(idx["nct100k"])) if cfg.stain.macenko else None
    done: list[str] = []
    keys = list(cfg.features.backbones)
    for key in keys:
        fdir = work / "features" / key
        needed = [fdir / "nct100k.npy", fdir / "val7k.npy"]
        is_primary = key == cfg.features.primary
        if is_primary:
            needed += [fdir / f"val7k__{v}.npy" for v in cfg.features.variants]
        if all(p.exists() for p in needed) and not force:
            log.info("[%s] features exist, skipping", key)
            done.append(key)
            continue
        bb = load_backbone(key, device())
        if bb is None:
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        for split, df in idx.items():
            out = fdir / f"{split}.npy"
            if out.exists() and not force:
                continue
            with timed(log, f"[{key}] {split} ({len(df)} patches)"):
                extract_split(bb, df, out, cfg, None, mac)
        if is_primary:
            for v in cfg.features.variants:
                out = fdir / f"val7k__{v}.npy"
                if out.exists() and not force:
                    continue
                with timed(log, f"[{key}] val7k variant {v}"):
                    extract_split(bb, idx["val7k"], out, cfg, v, mac)
            if cfg.features.extra_no_macenko and cfg.stain.macenko:
                ndir = work / "features" / f"{key}_nomacenko"
                ndir.mkdir(parents=True, exist_ok=True)
                for split, df in idx.items():
                    out = ndir / f"{split}.npy"
                    if out.exists() and not force:
                        continue
                    with timed(log, f"[{key}] {split} without Macenko"):
                        extract_split(bb, df, out, cfg, None, None)
        dump_json(fdir / "meta.json", {"backbone": key, "dim": bb.dim, "macenko": bool(mac and mac.norm)})
        done.append(key)
        del bb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not done and cfg.is_smoke:
        log.warning("No pretrained backbone available offline; smoke run falls back to the random 'toy' CNN.")
        cfg.features.backbones = ["toy"]
        cfg.features.primary = "toy"
        cfg.mil.baseline_backbone = "toy"
        return run(cfg, force)
    if not done:
        raise RuntimeError("No backbone could be loaded. Enable Internet on Kaggle (Settings → Internet).")
    dump_json(work / "features" / "available.json", {"backbones": done, "primary": cfg.features.primary})
    return done


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
