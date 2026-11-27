"""Compute all slide-level explanations on cancer-positive test mosaics and score them:
localisation metrics, faithfulness (deletion AOPC / insertion AUC), sanity (cascading
randomisation), stability under stain shift, runtime. Also MorphSal-map metrics for every
MorphSal run (seeds + ablations) for Table 5.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import torch

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger, timed
from core.provenance import write_results
from eval.metrics_xai import all_localization, aopc_deletion, blr, insertion_auc, morphalign_at_r, spearman
from eval.sanity import sanity_rhos, summarise
from train.bags import load_bagset
from train.train_mil import jobs, load_model
from xai.context import Ctx
from xai.slide_methods import METHOD_MODEL, explain, morphsal_saliency, probs_for, replaced

log = get_logger("xai")


def faithfulness(model, H, P, s: np.ndarray, base, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Deletion (MoRF) and insertion probability curves at 0,10,â€¦,100% of patches."""
    N = H.shape[1]
    order = torch.as_tensor(np.argsort(-s, kind="stable").copy(), device=H.device)
    ks = [int(round(N * k / steps)) for k in range(steps + 1)]
    rank = torch.empty(N, dtype=torch.long, device=H.device)
    rank[order] = torch.arange(N, device=H.device)
    del_masks = torch.stack([rank < k for k in ks])
    ins_masks = ~del_masks
    Hd, Pd = replaced(H, P, del_masks, base)
    Hi, Pi = replaced(H, P, ins_masks, base)
    return probs_for(model, Hd, Pd), probs_for(model, Hi, Pi)


def run(cfg, force: bool = False) -> dict:
    out_file = resolve(cfg, "results") / "xai_metrics.json"
    if out_file.exists() and not force:
        log.info("xai metrics exist, skipping")
        return {}
    ctx = Ctx(cfg)
    xc = cfg.xai
    methods = [m for m in xc.methods if METHOD_MODEL[m] in ctx.models]
    sel = ctx.cancer_idx(xc.n_slides)
    shap_n = int(xc.shap_slides)
    stain = ctx.test_variant("hed005")
    G = ctx.test.G
    per = defaultdict(lambda: defaultdict(list))
    curves = defaultdict(lambda: {"del": [], "ins": []})
    maps = {m: np.full((len(sel), G, G), np.nan, dtype=np.float32) for m in methods}
    bins = [ctx.test.slides[i]["witness_bin"] for i in sel]
    with timed(log, f"explanations on {len(sel)} cancer test slides Ã— {len(methods)} methods"):
        for j, i in enumerate(sel):
            it = torch.tensor([int(i)], device=ctx.device)
            H, P = ctx.test.batch(it)
            tmap = ctx.test.tmap[i]
            for m in methods:
                if m == "kernelshap" and j >= shap_n:
                    continue
                model = ctx.models[METHOD_MODEL[m]]
                if ctx.device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                s = explain(m, model, H, P, ctx.base, cfg)
                if ctx.device == "cuda":
                    torch.cuda.synchronize()
                per[m]["ms"].append((time.perf_counter() - t0) * 1000)
                maps[m][j] = s.reshape(G, G)
                for k, v in all_localization(s, tmap).items():
                    per[m][k].append(v)
                pd_, pi_ = faithfulness(model, H, P, s, ctx.base, xc.faithfulness_steps)
                per[m]["aopc_del"].append(aopc_deletion(pd_))
                per[m]["ins_auc"].append(insertion_auc(pi_))
                curves[m]["del"].append(pd_)
                curves[m]["ins"].append(pi_)
                if stain is not None and j < xc.stability_slides and (m != "kernelshap" or j < min(shap_n, 10)):
                    Hs, Ps = stain.batch(it)
                    per[m]["stability"].append(spearman(s, explain(m, model, Hs, Ps, ctx.base, cfg)))

    sanity = {}
    with timed(log, "sanity checks (cascading randomisation)"):
        for m in methods:
            n = xc.sanity_slides if m != "kernelshap" else min(5, xc.sanity_slides, shap_n)
            fn = (lambda mdl, H, P, _m=m: explain(_m, mdl, H, P, ctx.base, cfg))
            cs = []
            for i in sel[:n]:
                H, P = ctx.test.batch(torch.tensor([int(i)], device=ctx.device))
                cs.append(sanity_rhos(fn, ctx.models[METHOD_MODEL[m]], H, P, cfg.seed))
            sanity[m] = summarise(cs)

    res: dict = {"n_slides": int(len(sel)), "n_shap_slides": int(min(shap_n, len(sel))),
                 "explained_model": {m: f"{METHOD_MODEL[m]} ({ctx.prim}, seed {ctx.seed0})" for m in methods},
                 "methods": {}, "by_bin": {}}
    bins_a = np.array(bins)
    for m in methods:
        d = {}
        for k, v in per[m].items():
            arr = np.array(v, dtype=float)
            d[k] = {"mean": float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan"),
                    "std": float(np.nanstd(arr)) if np.isfinite(arr).any() else float("nan"), "n": int(len(arr))}
        d["sanity"] = sanity[m]
        d["deletion_curve"] = np.mean(curves[m]["del"], 0).tolist()
        d["insertion_curve"] = np.mean(curves[m]["ins"], 0).tolist()
        res["methods"][m] = d
        ma = np.array(per[m]["morphalign"], dtype=float)
        b = bins_a[: len(ma)]
        res["by_bin"][m] = [float(np.nanmean(ma[b == k])) if (b == k).any() else float("nan") for k in range(4)]
    res["ablation_maps"] = ablation_map_metrics(cfg, ctx, sel)
    out_dir = resolve(cfg, "work") / "xai"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "maps.npz", slide_idx=sel, ids=np.array([ctx.test.slides[i]["id"] for i in sel]),
                        **{f"map_{m}": v for m, v in maps.items()})
    write_results(out_file, res, cfg)
    for m in methods:
        md = res["methods"][m]
        log.info("%-14s MorphAlign %.3f  BLR %.3f  AOPC %.3f  sanity Ï %.3f  %.1f ms", m, md["morphalign"]["mean"],
                 md["blr"]["mean"], md["aopc_del"]["mean"], md["sanity"]["rho_mean"], md["ms"]["mean"])
    return res


def ablation_map_metrics(cfg, ctx: Ctx, sel: np.ndarray) -> dict:
    """MorphAlign@R and BLR of the MorphSal map for every trained MorphSal run."""
    out: dict = {}
    cache: dict = {}
    for spec in jobs(cfg):
        if spec.model != "morphsal" or not (spec.dir(cfg) / "model.pt").exists():
            continue
        fk = spec.feat_key
        if fk not in cache:
            cache = {fk: load_bagset(cfg, fk, "test", ctx.device)}
        bs = cache[fk]
        model = load_model(cfg, spec, ctx.device)
        ma, bl = [], []
        for i in sel:
            H, P = bs.batch(torch.tensor([int(i)], device=ctx.device))
            s = morphsal_saliency(model, H, P, cfg.mil.smoothing_steps)
            ma.append(morphalign_at_r(s, bs.tmap[i]))
            bl.append(blr(s, bs.tmap[i]))
        out[f"{spec.backbone}/{spec.name}/seed{spec.seed}"] = {"morphalign": float(np.nanmean(ma)),
                                                               "blr": float(np.nanmean(bl))}
    return out


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
