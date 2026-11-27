"""MosaicWSI: pseudo-slides on a G×G grid with a ground-truth tissue map.

Layout = Voronoi regions + a tissue grammar (tumor with stroma ring, lymphocytes at the
invasive margin, necrosis/mucin near tumor, background only on the border). Benign slides
contain stroma and debris at matched rates so "stroma ⇒ cancer" is not a usable shortcut.
Cancer slides follow a witness-rate schedule down to a single tumor patch.

Each slide is stored as one JSON line; patches are referenced by id, never copied.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, label as cc_label

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import dump_json
from core.tissue import BACK, CLASSES, DEB, IDX, LYM, MUC, N_CLASSES, STR, TUM

log = get_logger("mosaic")
K8 = np.ones((3, 3), bool)

BENIGN_POOL = [IDX[c] for c in ["NORM", "MUS", "ADI", "LYM", "MUC", "STR"]]
BENIGN_W = np.array([0.30, 0.22, 0.18, 0.12, 0.08, 0.10])
CANCER_BG_POOL = [IDX[c] for c in ["NORM", "MUS", "ADI", "LYM", "STR"]]
CANCER_BG_W = np.array([0.32, 0.25, 0.20, 0.10, 0.13])


# ----------------------------------------------------------------------------- geometry
def voronoi(rng: np.random.Generator, G: int, k: int) -> np.ndarray:
    seeds = rng.uniform(0, G, (k, 2))
    yy, xx = np.mgrid[0:G, 0:G] + 0.5
    d = (yy[..., None] - seeds[:, 0]) ** 2 + (xx[..., None] - seeds[:, 1]) ** 2
    return d.argmin(-1)


def neighbours8(r: int, c: int, G: int) -> list[tuple[int, int]]:
    return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if (dr or dc) and 0 <= r + dr < G and 0 <= c + dc < G]


def grow_blob(rng: np.random.Generator, allowed: np.ndarray, start: tuple[int, int], n: int) -> list[tuple[int, int]]:
    """Random region growing (4-connected frontier) inside ``allowed``; returns up to n cells."""
    G = allowed.shape[0]
    cells, seen = [start], {start}
    frontier = [start]
    while len(cells) < n and frontier:
        r, c = frontier[int(rng.integers(len(frontier)))]
        opts = [(r + a, c + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= r + a < G and 0 <= c + b < G and allowed[r + a, c + b] and (r + a, c + b) not in seen]
        if not opts:
            frontier.remove((r, c))
            continue
        nxt = opts[int(rng.integers(len(opts)))]
        seen.add(nxt)
        cells.append(nxt)
        frontier.append(nxt)
    return cells


# ----------------------------------------------------------------------------- biomarkers
def slide_biomarkers(tmap: np.ndarray, tsr_radius: int = 2) -> dict:
    """GT (or predicted) research biomarkers from a tissue map."""
    tum = tmap == TUM
    nonback = tmap != BACK
    n_nb = int(nonback.sum())
    out: dict = {"tumor_fraction": float(tum.sum() / max(n_nb, 1)), "tsr": None, "tsr_high": None,
                 "til_score": None}
    if tum.any():
        hood = binary_dilation(tum, structure=K8, iterations=tsr_radius)
        n_str = int(((tmap == STR) & hood).sum())
        n_tum = int(tum.sum())
        out["tsr"] = n_str / (n_str + n_tum)
        out["tsr_high"] = bool(out["tsr"] > 0.5)
        adj = binary_dilation(tum, structure=K8) & ~tum & nonback
        if adj.any():
            out["til_score"] = float((tmap[adj] == LYM).mean())
    return out


def composition(tmap: np.ndarray) -> list[float]:
    nb = tmap[tmap != BACK]
    if nb.size == 0:
        return [0.0] * N_CLASSES
    comp = np.bincount(nb.ravel(), minlength=N_CLASSES).astype(float) / nb.size
    return comp.tolist()


def witness_bin(frac: float, edges: list[float]) -> int:
    """Index of the witness-rate bin (0..3) for frac>0, else -1."""
    if frac <= 0:
        return -1
    for b in range(len(edges) - 1):
        if frac <= edges[b + 1]:
            return b
    return len(edges) - 2


# ----------------------------------------------------------------------------- layout
def _assign_regions(rng, regions, k, pool, w) -> np.ndarray:
    cls = rng.choice(pool, size=k, p=w / w.sum())
    return cls[regions]


def _add_border_back(rng, tmap, p) -> None:
    if rng.random() >= p:
        return
    G = tmap.shape[0]
    depth = int(rng.integers(1, 3))
    side = int(rng.integers(4))
    if side == 0:
        tmap[:depth, :] = BACK
    elif side == 1:
        tmap[-depth:, :] = BACK
    elif side == 2:
        tmap[:, :depth] = BACK
    else:
        tmap[:, -depth:] = BACK


def _small_blob(rng, tmap, cls, allowed, n_lo=3, n_hi=6) -> None:
    cand = np.argwhere(allowed)
    if len(cand) == 0:
        return
    start = tuple(cand[int(rng.integers(len(cand)))])
    for r, c in grow_blob(rng, allowed, start, int(rng.integers(n_lo, n_hi + 1))):
        tmap[r, c] = cls


def make_layout(rng: np.random.Generator, G: int, label: int, target_bin: int, mc) -> np.ndarray:
    """Ground-truth tissue map (G×G ints) for one pseudo-slide."""
    k = int(rng.integers(mc.k_regions[0], mc.k_regions[1] + 1))
    regions = voronoi(rng, G, k)
    if label == 0:
        tmap = _assign_regions(rng, regions, k, np.array(BENIGN_POOL), BENIGN_W)
        if not (tmap == STR).any():  # anti-shortcut: benign slides always carry stroma
            tmap[regions == int(rng.integers(k))] = STR
        _add_border_back(rng, tmap, mc.p_back_border)
        if rng.random() < mc.benign_p_deb:  # anti-shortcut: debris at the cancer-matched rate
            _small_blob(rng, tmap, DEB, tmap != BACK)
        return tmap

    tmap = _assign_regions(rng, regions, k, np.array(CANCER_BG_POOL), CANCER_BG_W)
    _add_border_back(rng, tmap, mc.p_back_border)
    nonback = tmap != BACK
    n_nb = int(nonback.sum())
    edges = mc.witness_bins
    lo, hi = edges[target_bin], edges[target_bin + 1]
    n_lo = max(1, int(np.floor(lo * n_nb)) + 1) if lo > 0 else 1
    n_hi = max(n_lo, int(np.floor(hi * n_nb)))
    n_target = int(rng.integers(n_lo, n_hi + 1))

    interior = nonback.copy()
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    if n_target <= 3:
        # needle in a haystack: 1–3 isolated tumor cells embedded in stroma
        cand = np.argwhere(interior)
        rng.shuffle(cand)
        placed: list[tuple[int, int]] = []
        for r, c in cand:
            if all(max(abs(r - a), abs(c - b)) > 2 for a, b in placed):
                placed.append((int(r), int(c)))
            if len(placed) == n_target:
                break
        for r, c in placed:
            for a, b in neighbours8(r, c, G):
                if tmap[a, b] != BACK:
                    tmap[a, b] = STR
            tmap[r, c] = TUM
    else:
        n_reg = int(rng.integers(1, min(3, n_target // 2) + 1))
        sizes = np.maximum(2, rng.multinomial(n_target - 2 * n_reg, np.ones(n_reg) / n_reg) + 2)
        allowed = interior.copy()
        for s in sizes:
            cand = np.argwhere(allowed)
            if len(cand) == 0:
                break
            start = tuple(cand[int(rng.integers(len(cand)))])
            for r, c in grow_blob(rng, allowed, start, int(s)):
                tmap[r, c] = TUM
                allowed[r, c] = False
        tum = tmap == TUM
        ring = binary_dilation(tum, K8) & ~tum & (tmap != BACK)
        tmap[ring & (rng.random((G, G)) < mc.p_str_ring)] = STR
        ring_str = ring & (tmap == STR)
        margin = binary_dilation(ring_str, K8) & ~ring & ~tum & (tmap != BACK)
        tmap[margin & (rng.random((G, G)) < mc.p_lym_margin)] = LYM

    # necrosis: inside a large tumor if possible, else elsewhere (keeps DEB rate matched to benign)
    if rng.random() < mc.p_deb_tumor:
        tum = tmap == TUM
        lab, n = cc_label(tum, structure=K8)
        big = [i for i in range(1, n + 1) if (lab == i).sum() >= 12]
        core = tum & ~binary_dilation(~tum, K8)
        if big and core.any():
            _small_blob(rng, tmap, DEB, core & np.isin(lab, big), 1, 3)
        else:
            _small_blob(rng, tmap, DEB, (tmap != BACK) & ~binary_dilation(tum, K8))
    if rng.random() < mc.p_muc_near:
        tum = tmap == TUM
        near = binary_dilation(tum, K8, iterations=3) & ~binary_dilation(tum, K8) & (tmap != BACK)
        _small_blob(rng, tmap, MUC, near, 2, 5)
    return tmap


def fill_patches(rng: np.random.Generator, tmap: np.ndarray, pools: dict[int, np.ndarray]) -> np.ndarray:
    """Real patch ids per cell, sampled without replacement within the slide (per class)."""
    ids = np.zeros(tmap.shape, dtype=np.int64)
    for c in np.unique(tmap):
        pos = np.argwhere(tmap == c)
        pool = pools[int(c)]
        ids[tuple(pos.T)] = rng.choice(pool, size=len(pos), replace=len(pos) > len(pool))
    return ids


def make_slide(rng, G, label, target_bin, pools, mc, sid, source) -> dict:
    tmap = make_layout(rng, G, label, target_bin, mc)
    bm = slide_biomarkers(tmap, mc.tsr_radius)
    return {
        "id": sid, "source": source, "grid": G,
        "patch_ids": fill_patches(rng, tmap, pools).tolist(),
        "tissue_map": tmap.tolist(),
        "label": int((tmap == TUM).any()),
        "tumor_fraction": bm["tumor_fraction"], "tsr": bm["tsr"], "tsr_high": bm["tsr_high"],
        "til_score": bm["til_score"],
        "witness_bin": witness_bin(bm["tumor_fraction"], mc.witness_bins),
        "composition": composition(tmap),
    }


def generate_split(n: int, source: str, pools: dict[int, np.ndarray], mc, seed: int, split: str) -> list[dict]:
    rng = np.random.default_rng([seed, sum(map(ord, split))])
    n_cancer = int(round(n * mc.cancer_rate))
    labels = np.array([1] * n_cancer + [0] * (n - n_cancer))
    rng.shuffle(labels)
    slides, ci = [], 0
    for i, y in enumerate(labels):
        b = ci % 4 if y else -1
        ci += int(y)
        s = make_slide(rng, mc.grid, int(y), b, pools, mc, f"{split}_{i:05d}", source)
        slides.append(s)
    return slides


def class_pools(index: pd.DataFrame, rows: np.ndarray | None = None) -> dict[int, np.ndarray]:
    df = index if rows is None else index.iloc[rows]
    return {ci: df.patch_id[df.label == ci].to_numpy() for ci in range(len(CLASSES))}


def patch_split(index: pd.DataFrame, train_frac: float, seed: int) -> np.ndarray:
    """Stratified patch-level split of NCT-CRC-HE-100K: 1 = train pool, 0 = val pool."""
    rng = np.random.default_rng(seed)
    is_tr = np.zeros(len(index), dtype=np.int8)
    for ci in range(len(CLASSES)):
        rows = np.flatnonzero(index.label.to_numpy() == ci)
        rng.shuffle(rows)
        is_tr[rows[: int(round(train_frac * len(rows)))]] = 1
    return is_tr


def save_jsonl(path: Path, slides: list[dict]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in slides:
            f.write(json.dumps(s) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    import json

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(cfg, force: bool = False) -> None:
    work = resolve(cfg, "work")
    out = work / "mosaics"
    if (out / "test.jsonl").exists() and not force:
        log.info("mosaics exist, skipping (use --force)")
        return
    idx_tr = pd.read_parquet(work / "index_nct100k.parquet")
    idx_te = pd.read_parquet(work / "index_val7k.parquet")
    is_tr = patch_split(idx_tr, cfg.data.train_frac, cfg.seed)
    np.save(work / "split_nct100k.npy", is_tr)
    mc = cfg.mosaic
    tr = generate_split(mc.n_train, "nct100k", class_pools(idx_tr, np.flatnonzero(is_tr == 1)), mc, cfg.seed, "train")
    va = generate_split(mc.n_val, "nct100k", class_pools(idx_tr, np.flatnonzero(is_tr == 0)), mc, cfg.seed, "val")
    te = generate_split(mc.n_test, "val7k", class_pools(idx_te), mc, cfg.seed, "test")
    for name, sl in (("train", tr), ("val", va), ("test", te)):
        save_jsonl(out / f"{name}.jsonl", sl)
        bins = np.bincount([s["witness_bin"] for s in sl if s["label"]], minlength=4).tolist()
        log.info("%s: %d slides, %d cancer, witness bins %s", name, len(sl), sum(s["label"] for s in sl), bins)
    dump_json(out / "summary.json", {k: len(v) for k, v in (("train", tr), ("val", va), ("test", te))})


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
