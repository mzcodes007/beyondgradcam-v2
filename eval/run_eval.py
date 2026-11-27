"""'eval' stage: classification (Table 2/4), trust layer (Table 6), robustness, biomarkers (Table 7),
ablations (Table 5) and headline numbers. Reads predictions and XAI results produced earlier;
writes results/*.json via the provenance-stamping writer."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from biomarkers.compute import evaluate as bm_evaluate
from biomarkers.compute import predicted as bm_predicted
from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import read_results, write_results
from data.mosaic import load_jsonl
from eval.metrics_cls import (
    bootstrap_ci,
    cls_metrics,
    ece,
    paired_bootstrap_p,
    reliability,
    safe_auc,
    sigmoid,
    stratified_auc,
)
from eval.metrics_xai import morphalign_at_r
from features.store import available, baseline_backbone, load_logits
from train.bags import load_bagset
from train.train_mil import RunSpec, load_model, predict
from trust import conformal as cf
from trust.calibration import apply_temperature
from trust.ood import energy_score, mahalanobis_score, ood_metrics
from trust.uncertainty import mc_dropout, risk_coverage
from xai.context import compute_baseline, dev
from xai.slide_methods import emb_gradcam, morphsal_saliency

log = get_logger("eval")

BB_LABEL = {"vits_in": "ViT-S ImageNet", "phikon": "Phikon", "phikon_v2": "Phikon-v2", "hoptimus0": "H-optimus-0",
            "toy": "Toy CNN"}
MODEL_LABEL = {"abmil": "ABMIL", "transmil": "TransMIL", "clam_sb": "CLAM-SB", "morphsal": "MorphSal-MIL"}
OOD_VARIANTS = ["ood_blur", "ood_jpeg10", "ood_pen", "ood_gray", "ood_stain"]
ROBUST_VARIANTS = ["hed002", "hed005", "hed010", "blur", "jpeg"]
ABLATION_ROWS = [("Full model", None), ("−L_bc", "no_bc"), ("−graph (no GAT)", "no_graph"),
                 ("−morph prior term", "no_prior"), ("−concept bottleneck", "no_concept"),
                 ("JS gate → constant gate", "const_gate"), ("backbone vits_in instead of phikon", "vits_in"),
                 ("Macenko off", "no_macenko")]


def _temp(d) -> float:
    f = d / "calib.json"
    return float(json.loads(f.read_text())["T"]) if f.exists() else 1.0


def seed_preds(cfg, backbone: str, model: str, seeds, ablation: str | None = None) -> list[dict]:
    out = []
    for s in seeds:
        d = RunSpec(backbone, model, int(s), ablation).dir(cfg)
        if (d / "preds.npz").exists():
            pr = dict(np.load(d / "preds.npz"))
            pr["T"] = _temp(d)
            pr["seed"] = int(s)
            out.append(pr)
    return out


def table2_rows(cfg) -> list[tuple[str, str, str]]:
    _, prim = available(cfg)
    base = baseline_backbone(cfg)
    rows = [(f"ABMIL ({BB_LABEL.get(base, base)}, M1 baseline)", base, "abmil")]
    rows += [(f"{MODEL_LABEL[m]} ({BB_LABEL.get(prim, prim)})", prim, m) for m in ["abmil", "transmil", "clam_sb", "morphsal"]]
    return rows


def classification(cfg, y: np.ndarray, bins: np.ndarray) -> dict:
    res: dict = {"rows": {}}
    ens: dict[tuple[str, str], np.ndarray] = {}
    for label, bb, m in table2_rows(cfg):
        sp = seed_preds(cfg, bb, m, cfg.mil.seeds)
        if not sp:
            continue
        per = []
        for pr in sp:
            raw = sigmoid(pr["test_logit"])
            cal = apply_temperature(pr["test_logit"], pr["T"])
            mt = cls_metrics(y, cal, cfg.trust.ece_bins)
            mt["ece_before_ts"] = ece(y, raw, cfg.trust.ece_bins)
            mt["T"] = pr["T"]
            mt["seed"] = pr["seed"]
            per.append(mt)
        p_ens = np.mean([apply_temperature(pr["test_logit"], pr["T"]) for pr in sp], 0)
        ens[(bb, m)] = p_ens
        keys = [k for k in per[0] if isinstance(per[0][k], float)]
        agg = {k: {"mean": float(np.nanmean([p[k] for p in per])), "std": float(np.nanstd([p[k] for p in per]))}
               for k in keys}
        lo, hi = bootstrap_ci(y, p_ens, n=cfg.trust.bootstrap, seed=cfg.seed)
        res["rows"][label] = {"backbone": bb, "model": m, "n_seeds": len(sp), "per_seed": per, "agg": agg,
                              "ensemble_auc": safe_auc(y, p_ens), "ensemble_auc_ci": [lo, hi],
                              "witness_auc": stratified_auc(y, p_ens, bins)}
    _, prim = available(cfg)
    if (prim, "morphsal") in ens and (prim, "abmil") in ens:
        res["paired_test_morphsal_vs_abmil"] = paired_bootstrap_p(y, ens[(prim, "morphsal")], ens[(prim, "abmil")],
                                                                  cfg.trust.bootstrap, cfg.seed)
    sp = seed_preds(cfg, prim, "morphsal", cfg.mil.seeds[:1])
    if sp:
        res["reliability"] = {"before": reliability(y, sigmoid(sp[0]["test_logit"]), cfg.trust.ece_bins),
                              "after": reliability(y, apply_temperature(sp[0]["test_logit"], sp[0]["T"]),
                                                   cfg.trust.ece_bins)}
    res["_ensembles"] = {f"{bb}/{m}": v for (bb, m), v in ens.items()}
    return res


def trust_layer(cfg, y: np.ndarray, cls: dict) -> dict:
    _, prim = available(cfg)
    work = resolve(cfg, "work")
    conf = json.loads((work / "trust" / "conformal.json").read_text())
    p = cls["_ensembles"].get(f"{prim}/morphsal")
    out: dict = {"conformal": {"alpha": conf["alpha"], "model": conf["model"]}}
    lac = cf.lac_sets(p, conf["lac_qhat"])
    aps = cf.aps_sets(p, conf["aps_qhat"])
    out["conformal"]["lac"] = cf.evaluate(lac, y)
    out["conformal"]["aps"] = cf.evaluate(aps, y)
    sp = seed_preds(cfg, prim, "morphsal", cfg.mil.seeds)
    probs = np.stack([apply_temperature(pr["test_logit"], pr["T"]) for pr in sp])
    std = probs.std(0)
    device = dev()
    spec0 = RunSpec(prim, "morphsal", int(cfg.mil.seeds[0]))
    model = load_model(cfg, spec0, device)
    test = load_bagset(cfg, prim, "test", device)
    mc_mean, mc_std = mc_dropout(model, test, cfg.trust.mc_passes, _temp(spec0.dir(cfg)), seed=cfg.seed)
    out["uncertainty"] = {
        "ensemble_mean_std": float(std.mean()), "mc_dropout_mean_std": float(mc_std.mean()),
        "mc_dropout_auc": safe_auc(y, mc_mean),
        "risk_coverage": {"confidence": risk_coverage(y, p), "ensemble_std": risk_coverage(y, p, std),
                          "mc_dropout_std": risk_coverage(y, mc_mean, mc_std)},
    }
    # OOD
    st = np.load(work / "trust" / "ood_stats.npz")
    stats = {"mus": st["mus"], "prec": st["prec"]}
    n = min(int(cfg.trust.ood_slides), len(test))
    Z_id = predict(model, _subset(test, n), keep_attn=False)["Z"]
    s_id = mahalanobis_score(Z_id, stats)
    rng = np.random.default_rng(cfg.seed)
    lg_id = load_logits(cfg, prim, "val7k")
    pidx = rng.choice(len(lg_id), size=min(5000, len(lg_id)), replace=False)
    e_id = energy_score(np.asarray(lg_id)[pidx])
    ood: dict = {}
    pooled_m, pooled_e = [], []
    for v in OOD_VARIANTS:
        bs = _variant(cfg, prim, v, test, device)
        if bs is None:
            continue
        s_ood = mahalanobis_score(predict(model, _subset(bs, n), keep_attn=False)["Z"], stats)
        e_ood = energy_score(np.asarray(load_logits(cfg, prim, "val7k", v))[pidx])
        ood[v] = {"mahalanobis": ood_metrics(s_id, s_ood), "energy": ood_metrics(e_id, e_ood),
                  "hist": {"id": s_id.tolist(), "ood": s_ood.tolist()}}
        pooled_m.append(s_ood)
        pooled_e.append(e_ood)
    if pooled_m:
        out["ood"] = {"per_type": ood, "pooled_mahalanobis": ood_metrics(s_id, np.concatenate(pooled_m)),
                      "pooled_energy": ood_metrics(e_id, np.concatenate(pooled_e))}
    out["robustness"] = robustness(cfg, prim, test, y, device)
    return out


def _subset(bs, n):
    from dataclasses import replace

    return replace(bs, slides=bs.slides[:n], ids=bs.ids[:n], y=bs.y[:n], frac=bs.frac[:n], comp=bs.comp[:n],
                   tmap=bs.tmap[:n])


def _variant(cfg, prim, v, test, device):
    from features.store import feat_dir

    if not (feat_dir(cfg, prim) / f"logits_val7k__{v}.npy").exists():
        return None
    return load_bagset(cfg, prim, "test", device, variant=v, slides=test.slides)


def robustness(cfg, prim, test, y, device) -> dict:
    s0 = int(cfg.mil.seeds[0])
    ms = load_model(cfg, RunSpec(prim, "morphsal", s0), device)
    ab = load_model(cfg, RunSpec(prim, "abmil", s0), device) if RunSpec(prim, "abmil", s0).dir(cfg).joinpath(
        "model.pt").exists() else None
    canc = np.flatnonzero(y == 1)[:100]

    def score(bs) -> dict:
        r = {"auc_morphsal": safe_auc(y, predict(ms, bs, keep_attn=False)["logit"])}
        if ab is not None:
            r["auc_abmil"] = safe_auc(y, predict(ab, bs, keep_attn=False)["logit"])
        ma_m, ma_g = [], []
        for i in canc:
            H, P = bs.batch(torch.tensor([int(i)], device=device))
            ma_m.append(morphalign_at_r(morphsal_saliency(ms, H, P, cfg.mil.smoothing_steps), bs.tmap[i]))
            if ab is not None:
                ma_g.append(morphalign_at_r(emb_gradcam(ab, H, P), bs.tmap[i]))
        r["morphalign_morphsal"] = float(np.nanmean(ma_m))
        if ma_g:
            r["morphalign_gradcam"] = float(np.nanmean(ma_g))
        return r

    out = {"clean": score(test)}
    for v in ROBUST_VARIANTS:
        bs = _variant(cfg, prim, v, test, device)
        if bs is not None:
            out[v] = score(bs)
    if "hed005" in out:
        out["auc_drop_hed005_morphsal"] = out["clean"]["auc_morphsal"] - out["hed005"]["auc_morphsal"]
        if "auc_abmil" in out["clean"]:
            out["auc_drop_hed005_abmil"] = out["clean"]["auc_abmil"] - out["hed005"]["auc_abmil"]
    return out


def biomarkers(cfg, slides: list[dict]) -> dict:
    _, prim = available(cfg)
    sp = seed_preds(cfg, prim, "morphsal", cfg.mil.seeds[:1])
    if not sp:
        return {}
    probs = np.asarray(load_logits(cfg, prim, "val7k"))
    preds = []
    for i, s in enumerate(slides):
        ids = np.asarray(s["patch_ids"]).ravel()
        frac = float(sp[0]["test_frac"][i]) if "test_frac" in sp[0] else None
        preds.append(bm_predicted(probs[ids], s["grid"], frac, cfg.mosaic.tsr_radius))
    return bm_evaluate(slides, preds)


def ablations(cfg, y: np.ndarray, xai: dict | None) -> dict:
    _, prim = available(cfg)
    base = baseline_backbone(cfg)
    amap = (xai or {}).get("ablation_maps", {})
    rows = {}
    for label, abl in ABLATION_ROWS:
        if abl is None:
            bb, a, seeds = prim, None, cfg.mil.seeds
        elif abl == "vits_in":
            if base == prim:
                continue
            bb, a, seeds = base, None, cfg.ablations.seeds
        else:
            bb, a, seeds = prim, abl, cfg.ablations.seeds
        sp = seed_preds(cfg, bb, "morphsal", seeds, a)
        if not sp:
            continue
        name = "morphsal" + (f"__{a}" if a else "")
        keys = [f"{bb}/{name}/seed{pr['seed']}" for pr in sp]
        ma = [amap[k]["morphalign"] for k in keys if k in amap]
        bl = [amap[k]["blr"] for k in keys if k in amap]
        aucs = [safe_auc(y, pr["test_logit"]) for pr in sp]
        rows[label] = {"auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "n_seeds": len(sp),
                       "morphalign": float(np.mean(ma)) if ma else float("nan"),
                       "blr": float(np.mean(bl)) if bl else float("nan")}
    return {"rows": rows}


def headline(cfg, cls: dict, tr: dict, xai: dict | None, tissue: dict | None) -> dict:
    _, prim = available(cfg)
    rows = cls["rows"]
    t2 = table2_rows(cfg)

    def auc(i):
        lab = t2[i][0]
        return rows[lab]["agg"]["auc"]["mean"] if lab in rows else None

    h: dict = {"AUC_MORPHSAL": auc(4), "AUC_ABMIL_M1": auc(0)}
    if xai:
        mt = xai["methods"]
        h["MORPHALIGN_MORPHSAL"] = mt.get("morphsal", {}).get("morphalign", {}).get("mean")
        h["MORPHALIGN_GRADCAM"] = mt.get("emb_gradcam", {}).get("morphalign", {}).get("mean")
        b_g = mt.get("emb_gradcam", {}).get("blr", {}).get("mean")
        b_m = mt.get("morphsal", {}).get("blr", {}).get("mean")
        h["BLR_REDUCTION_PCT"] = 100 * (b_g - b_m) / b_g if b_g and b_m is not None else None
        h["AOPC_MORPHSAL"] = mt.get("morphsal", {}).get("aopc_del", {}).get("mean")
    h["COVERAGE"] = tr["conformal"]["lac"]["coverage"]
    h["DEFERRAL_RATE"] = tr["conformal"]["lac"]["deferral_rate"]
    h["OOD_AUROC"] = tr.get("ood", {}).get("pooled_mahalanobis", {}).get("auroc")
    if tissue:
        tb = tissue["backbones"].get(prim, {})
        if tb:
            h["TISSUE_ACC_PHIKON"] = tb[tb["selected"]]["test_acc"]
    return h


def run(cfg, force: bool = False) -> dict:
    R = resolve(cfg, "results")
    work = resolve(cfg, "work")
    slides = load_jsonl(work / "mosaics" / "test.jsonl")
    y = np.array([s["label"] for s in slides])
    bins = np.array([s["witness_bin"] for s in slides])
    cls = classification(cfg, y, bins)
    ens = cls.pop("_ensembles")
    write_results(R / "cls_metrics.json", cls, cfg)
    log.info("classification done (%d rows)", len(cls["rows"]))
    cls["_ensembles"] = ens
    tr = trust_layer(cfg, y, cls)
    write_results(R / "trust.json", tr, cfg)
    log.info("trust layer: coverage %.3f deferral %.3f", tr["conformal"]["lac"]["coverage"],
             tr["conformal"]["lac"]["deferral_rate"])
    write_results(R / "biomarkers.json", biomarkers(cfg, slides), cfg)
    xai = read_results(R / "xai_metrics.json")
    write_results(R / "ablations.json", ablations(cfg, y, xai), cfg)
    h = headline(cfg, cls, tr, xai, read_results(R / "tissue_head.json"))
    write_results(R / "headline.json", {"values": h}, cfg)
    log.info("headline: %s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()})
    _ = compute_baseline  # exported for demo builder
    return h


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
