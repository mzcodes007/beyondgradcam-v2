"""Train the 9-class tissue head (linear probe + 2-layer MLP) on frozen embeddings.

Train on the 85% patch pool of NCT-CRC-HE-100K, select on the 15% pool, report on CRC-VAL-HE-7K.
Saves the selected head and its logits for every cached feature file of that backbone.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger, timed
from core.provenance import read_results, seed_everything, write_results
from features.store import available
from models.tissue_head import TissueHead

log = get_logger("tissue")


def dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit_head(kind: str, Xtr, ytr, Xva, yva, cfg) -> tuple[TissueHead, float]:
    tc = cfg.tissue_head
    seed_everything(cfg.seed)
    d = dev()
    Xtr_t = torch.as_tensor(np.asarray(Xtr), dtype=torch.float32, device=d)
    ytr_t = torch.as_tensor(ytr, device=d)
    Xva_t = torch.as_tensor(np.asarray(Xva), dtype=torch.float32, device=d)
    head = TissueHead(Xtr_t.shape[1], 9, kind, tc.hidden).to(d)
    head.set_norm(Xtr_t.mean(0), Xtr_t.std(0))
    opt = torch.optim.AdamW(head.parameters(), lr=tc.lr, weight_decay=tc.wd)
    steps = int(np.ceil(len(Xtr_t) / tc.batch_size)) * tc.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state = -1.0, None
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    for _ in range(tc.epochs):
        head.train()
        perm = torch.randperm(len(Xtr_t), generator=g).to(d)
        for i in range(0, len(perm), tc.batch_size):
            b = perm[i:i + tc.batch_size]
            loss = F.cross_entropy(head(Xtr_t[b]), ytr_t[b], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            acc = (head(Xva_t).argmax(1).cpu().numpy() == yva).mean()
        if acc > best:
            best, best_state = float(acc), {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval(), best


@torch.no_grad()
def logits_for(head: TissueHead, X: np.ndarray, bs: int = 16384) -> np.ndarray:
    d = next(head.parameters()).device
    out = [head(torch.as_tensor(np.asarray(X[i:i + bs]), dtype=torch.float32, device=d)).cpu().numpy()
           for i in range(0, len(X), bs)]
    return np.concatenate(out).astype(np.float32)


def train_for_dir(fdir: Path, cfg, idx_tr: pd.DataFrame, idx_te: pd.DataFrame, is_tr: np.ndarray, force: bool) -> dict:
    res_file = fdir / "tissue_head.json"
    if (fdir / "tissue_head.pt").exists() and res_file.exists() and not force:
        return read_results(res_file)["metrics"]
    X = np.load(fdir / "nct100k.npy", mmap_mode="r")
    Xte = np.load(fdir / "val7k.npy", mmap_mode="r")
    y, yte = idx_tr.label.to_numpy(), idx_te.label.to_numpy()
    tr, va = np.flatnonzero(is_tr == 1), np.flatnonzero(is_tr == 0)
    metrics: dict = {}
    heads = {}
    for kind in ("linear", "mlp"):
        with timed(log, f"[{fdir.name}] tissue head {kind}"):
            head, va_acc = fit_head(kind, X[tr], y[tr], X[va], y[va], cfg)
        pred = logits_for(head, Xte).argmax(1)
        metrics[kind] = {"val_acc": va_acc, "test_acc": float(accuracy_score(yte, pred)),
                         "test_macro_f1": float(f1_score(yte, pred, average="macro"))}
        heads[kind] = head
        log.info("[%s] %s  val acc %.4f | 7K acc %.4f macro-F1 %.4f", fdir.name, kind, va_acc,
                 metrics[kind]["test_acc"], metrics[kind]["test_macro_f1"])
    sel = max(heads, key=lambda k: metrics[k]["val_acc"])  # selected on val, never on test
    metrics["selected"] = sel
    head = heads[sel]
    torch.save({"state_dict": head.state_dict(), "config": head.config()}, fdir / "tissue_head.pt")
    for f in sorted(fdir.glob("*.npy")):
        if f.name.startswith(("logits_", "probs_")):
            continue
        np.save(fdir / f"logits_{f.stem}.npy", logits_for(head, np.load(f, mmap_mode="r")))
    write_results(res_file, {"metrics": metrics}, cfg)
    return metrics


def load_head(fdir: Path, device: str = "cpu") -> TissueHead:
    ck = torch.load(fdir / "tissue_head.pt", map_location=device, weights_only=False)
    c = ck["config"]
    h = TissueHead(c["in_dim"], 9, c["kind"], c["hidden"])
    h.load_state_dict(ck["state_dict"])
    return h.eval().to(device)


def run(cfg, force: bool = False) -> dict:
    work = resolve(cfg, "work")
    idx_tr = pd.read_parquet(work / "index_nct100k.parquet")
    idx_te = pd.read_parquet(work / "index_val7k.parquet")
    from data.mosaic import patch_split

    split_file = work / "split_nct100k.npy"
    is_tr = np.load(split_file) if split_file.exists() else patch_split(idx_tr, cfg.data.train_frac, cfg.seed)
    np.save(split_file, is_tr)
    bbs, _ = available(cfg)
    out: dict = {}
    for d in sorted((work / "features").iterdir()):
        if d.is_dir() and (d / "nct100k.npy").exists() and (d.name in bbs or d.name.endswith("_nomacenko")):
            out[d.name] = train_for_dir(d, cfg, idx_tr, idx_te, is_tr, force)
    write_results(resolve(cfg, "results") / "tissue_head.json", {"backbones": out}, cfg)
    return out


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
