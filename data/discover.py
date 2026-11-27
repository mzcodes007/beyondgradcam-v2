"""Locate NCT-CRC-HE-100K and CRC-VAL-HE-7K under a data root and build patch indices.

A dataset root is any directory whose immediate sub-folders include the 9 tissue classes.
The larger candidate (~100K images) is the train source, the smaller (~7.2K) the external test.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import dump_json
from core.tissue import CLASSES

log = get_logger("discover")
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def _class_dirs(d: Path) -> dict[str, Path] | None:
    try:
        subs = {e.name.upper(): Path(e.path) for e in os.scandir(d) if e.is_dir()}
    except OSError:
        return None
    if all(c in subs for c in CLASSES):
        return {c: subs[c] for c in CLASSES}
    return None


def _count(dirs: dict[str, Path]) -> int:
    return sum(1 for d in dirs.values() for e in os.scandir(d) if Path(e.name).suffix.lower() in IMG_EXT)


def find_candidates(root: Path) -> list[dict]:
    """Walk ``root`` and return every directory that looks like a 9-class patch dataset."""
    cands: list[dict] = []
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        d = Path(dirpath)
        cd = _class_dirs(d)
        if cd is not None:
            cands.append({"path": d, "dirs": cd, "n": _count(cd)})
            dirnames[:] = []  # do not descend into class folders
    return cands


def discover(root: Path) -> dict:
    """Return ``{"train": {...}, "test": {...}}``; raise with a clear message if one is missing."""
    if not root.exists():
        raise FileNotFoundError(f"Data root {root} does not exist. Attach NCT-CRC-HE-100K and "
                                f"CRC-VAL-HE-7K (Kaggle) or pass --set paths.data_root=...")
    cands = [c for c in find_candidates(root) if c["n"] > 0]
    for c in cands:
        log.info("candidate %s (%d images)", c["path"], c["n"])
    if len(cands) < 2:
        raise RuntimeError(
            f"Found {len(cands)} dataset folder(s) with the 9 class sub-folders under {root}; need 2 "
            f"(NCT-CRC-HE-100K for training, CRC-VAL-HE-7K for external test). Found: "
            f"{[str(c['path']) for c in cands]}")
    # Prefer the stain-normalised release over '-NONORM' copies when both are attached.
    def rank(c: dict) -> tuple:
        return ("NONORM" in str(c["path"]).upper(), -c["n"])

    cands.sort(key=rank)
    train = max((c for c in cands if "NONORM" not in str(c["path"]).upper()), key=lambda c: c["n"],
                default=cands[0])
    rest = [c for c in cands if c["path"] != train["path"] and "NONORM" not in str(c["path"]).upper()]
    if not rest:
        raise RuntimeError("Only one usable dataset found; the external test set CRC-VAL-HE-7K is missing.")
    test = max((c for c in rest if c["n"] < train["n"]), key=lambda c: c["n"], default=None)
    if test is None:
        raise RuntimeError("Could not tell train (~100K) and test (~7.2K) apart by image count.")
    if train["n"] < 50_000 or not 5_000 <= test["n"] <= 10_000:
        log.warning("Unexpected image counts (train=%d, test=%d). Fine for smoke/synthetic runs.",
                    train["n"], test["n"])
    return {"train": train, "test": test}


def build_index(dirs: dict[str, Path], limit: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Sorted, deterministic patch index: patch_id, path, cls, label."""
    rows = []
    for ci, c in enumerate(CLASSES):
        files = sorted(e.path for e in os.scandir(dirs[c]) if Path(e.name).suffix.lower() in IMG_EXT)
        rows += [(f, c, ci) for f in files]
    df = pd.DataFrame(rows, columns=["path", "cls", "label"])
    if limit and len(df) > limit:
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(n=max(1, int(round(limit * len(g) / len(df)))), random_state=seed))
        df = df.sort_values(["label", "path"])
    df = df.reset_index(drop=True)
    df.insert(0, "patch_id", range(len(df)))
    return df


def run(cfg) -> dict:
    work = resolve(cfg, "work")
    if cfg.data.synthetic:
        from data.synthetic import generate

        generate(cfg)
    root = resolve(cfg, "data_root")
    found = discover(root)
    work.mkdir(parents=True, exist_ok=True)
    idx_tr = build_index(found["train"]["dirs"], cfg.data.max_patches_train, cfg.seed)
    idx_te = build_index(found["test"]["dirs"], cfg.data.max_patches_test, cfg.seed)
    idx_tr.to_parquet(work / "index_nct100k.parquet")
    idx_te.to_parquet(work / "index_val7k.parquet")
    summary = {"train_path": str(found["train"]["path"]), "train_n": len(idx_tr),
               "test_path": str(found["test"]["path"]), "test_n": len(idx_te),
               "train_class_counts": idx_tr.cls.value_counts().to_dict(),
               "test_class_counts": idx_te.cls.value_counts().to_dict()}
    dump_json(work / "discovery.json", summary)
    log.info("train=%s (%d)  test=%s (%d)", summary["train_path"], len(idx_tr), summary["test_path"], len(idx_te))
    return summary


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    run(config_from_args(p.parse_args()))


if __name__ == "__main__":
    main()
