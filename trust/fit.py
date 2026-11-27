"""'calibrate' stage: temperature per run (val), conformal thresholds and OOD statistics for the
primary MorphSal-MIL ensemble. Outputs go to run dirs and ``{work}/trust``."""
from __future__ import annotations

import argparse
import json

import numpy as np

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import dump_json
from data.mosaic import load_jsonl
from eval.metrics_cls import sigmoid
from features.store import available, load_logits
from train.train_mil import RunSpec, jobs
from trust import conformal as cf
from trust.calibration import apply_temperature, fit_temperature
from trust.ood import energy_score, mahalanobis_fit, mahalanobis_score

log = get_logger("calibrate")


def labels(cfg, split: str) -> np.ndarray:
    return np.array([s["label"] for s in load_jsonl(resolve(cfg, "work") / "mosaics" / f"{split}.jsonl")])


def ensemble_val_probs(cfg, backbone: str, model: str, seeds) -> np.ndarray:
    ps = []
    for s in seeds:
        d = RunSpec(backbone, model, int(s)).dir(cfg)
        if (d / "preds.npz").exists():
            T = json.loads((d / "calib.json").read_text())["T"]
            ps.append(apply_temperature(np.load(d / "preds.npz")["val_logit"], T))
    return np.mean(ps, 0)


def run(cfg, force: bool = False) -> dict:
    y_val = labels(cfg, "val")
    for spec in jobs(cfg):
        d = spec.dir(cfg)
        if not (d / "preds.npz").exists() or ((d / "calib.json").exists() and not force):
            continue
        z = np.load(d / "preds.npz")["val_logit"]
        T = fit_temperature(z, y_val)
        dump_json(d / "calib.json", {"T": T, "val_nll_before": float(_nll(z, y_val, 1.0)),
                                     "val_nll_after": float(_nll(z, y_val, T))})
    _, prim = available(cfg)
    out = resolve(cfg, "work") / "trust"
    alpha = float(cfg.trust.alpha)
    p_val = ensemble_val_probs(cfg, prim, "morphsal", cfg.mil.seeds)
    conf = {"alpha": alpha, "model": f"morphsal ({prim}) {len(cfg.mil.seeds)}-seed ensemble, TS-calibrated",
            "lac_qhat": cf.lac_fit(p_val, y_val, alpha), "aps_qhat": cf.aps_fit(p_val, y_val, alpha),
            "n_cal": int(len(y_val))}
    dump_json(out / "conformal.json", conf)
    # OOD statistics (seed-0 MorphSal bag embeddings; tissue-head energy on ID patches)
    d0 = RunSpec(prim, "morphsal", int(cfg.mil.seeds[0])).dir(cfg)
    pr = np.load(d0 / "preds.npz")
    st = mahalanobis_fit(pr["train_Z"], labels(cfg, "train"))
    val_m = mahalanobis_score(pr["val_Z"], st)
    is_tr = np.load(resolve(cfg, "work") / "split_nct100k.npy")
    e_id = energy_score(load_logits(cfg, prim, "nct100k")[np.flatnonzero(is_tr == 0)])
    np.savez(out / "ood_stats.npz", mus=st["mus"], prec=st["prec"], classes=st["classes"],
             maha_thr=np.quantile(val_m, 0.95), energy_thr=np.quantile(e_id, 0.95))
    log.info("conformal q̂ LAC=%.3f APS=%.3f | Mahalanobis thr=%.1f", conf["lac_qhat"], conf["aps_qhat"],
             np.quantile(val_m, 0.95))
    return conf


def _nll(z, y, T) -> float:
    p = np.clip(sigmoid(np.asarray(z) / T), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
