"""Write results/RESULTS_FOR_REPORT.md: Tables 1–8 + headline numbers, read ONLY from results JSON
(and the Arena SQLite DB if votes exist). Missing inputs render as '–', never as made-up values."""
from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import DISCLAIMER, SMOKE_WATERMARK, is_smoke, read_results, write_results
from eval.arena import arena_stats
from eval.plotstyle import METHOD_LABELS

log = get_logger("report")
METHODS = ["attention", "emb_gradcam", "emb_gradcampp", "ig", "kernelshap", "rollout", "morphsal"]
BINS = ["Bin 1: 1 patch – 1%", "Bin 2: (1%, 5%]", "Bin 3: (5%, 15%]", "Bin 4: (15%, 40%]"]


def f(v, nd: int = 3, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    if pct:
        return f"{100 * v:.1f}%"
    return f"{v:.{nd}f}"


def ms(d: dict | None, nd: int = 3) -> str:
    if not d:
        return "–"
    if d.get("std") is None or (isinstance(d["std"], float) and math.isnan(d["std"])):
        return f(d.get("mean"), nd)
    return f"{f(d['mean'], nd)} ± {f(d['std'], nd)}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def arena_votes(db: Path) -> list[tuple[str, str, str]]:
    if not db.exists():
        return []
    try:
        with sqlite3.connect(db) as c:
            return [tuple(r) for r in c.execute("SELECT method_a, method_b, winner FROM arenavote")]
    except sqlite3.Error:
        return []


def build(cfg) -> str:
    R = resolve(cfg, "results")
    files = {k: read_results(R / f"{k}.json") for k in
             ["tissue_head", "cls_metrics", "xai_metrics", "trust", "biomarkers", "ablations", "headline"]}
    smoke = any(is_smoke(v) for v in files.values() if v)
    prov = next((v["_provenance"] for v in files.values() if v), {})
    L: list[str] = ["# BeyondGradCAM 2.0 — Results for report", ""]
    if smoke:
        L += [f"> ⚠️ **{SMOKE_WATERMARK}** — produced by `--budget smoke` on synthetic data. Do not report.", ""]
    L += [f"Budget `{prov.get('budget')}` · git `{prov.get('git_hash')}` · seed {prov.get('seed')} · generated "
          f"{prov.get('timestamp')}. Every value below is read from `results/*.json`.", ""]

    # Table 1
    t = files["tissue_head"]
    rows = []
    if t:
        for bb, m in t["backbones"].items():
            if bb.endswith("_nomacenko"):
                continue
            sel = m[m["selected"]]
            rows.append([f"{bb} ({m['selected']} head)", f(sel["test_acc"]), f(sel["test_macro_f1"])])
    L += ["## Table 1 – Tissue classification (9-class, CRC-VAL-HE-7K)", "",
          md_table(["Backbone", "Accuracy", "Macro-F1"], rows), ""]

    # Table 2
    c = files["cls_metrics"]
    rows = []
    if c:
        for lab, r in c["rows"].items():
            a = r["agg"]
            ci = r["ensemble_auc_ci"]
            rows.append([lab, f"{ms(a['auc'])} [{f(ci[0])}, {f(ci[1])}]", ms(a["auprc"]), ms(a["bal_acc"]),
                         ms(a["sens_at_95spec"]), ms(a["ece"]), ms(a["brier"])])
    n_test = next(iter(c["rows"].values()))["per_seed"][0]["n"] if c and c["rows"] else "–"
    n_boot = c["_provenance"]["config"]["trust"]["bootstrap"] if c else "–"
    L += ["## Table 2 – Slide-level cancer detection", "",
          f"Test: {n_test} MosaicWSI slides built only from CRC-VAL-HE-7K (patient-disjoint from training). "
          f"mean ± std over seeds; 95% CI = bootstrap ({n_boot}×) of the seed-ensembled probabilities. ECE after "
          "temperature scaling fitted on validation.", "",
          md_table(["Model", "AUC [95% CI]", "AUPRC", "Bal. Acc", "Sens@95%Spec", "ECE (after TS)", "Brier"], rows), ""]
    if c and c.get("paired_test_morphsal_vs_abmil"):
        p = c["paired_test_morphsal_vs_abmil"]
        L += [f"Paired bootstrap, MorphSal-MIL vs ABMIL (same backbone): ΔAUC = {f(p['delta_auc'], 4)}, "
              f"p = {f(p['p_value'], 4)} ({p['n_boot']} resamples).", ""]

    # Table 3
    x = files["xai_metrics"]
    rows = []
    if x:
        for m in METHODS:
            d = x["methods"].get(m)
            if not d:
                continue
            g = lambda k, d=d: ms(d.get(k))
            rows.append([METHOD_LABELS[m], g("morphalign"), g("smt"), g("blr"), g("coherence"), g("loc_iou"),
                         f(d["pointing"]["mean"]), g("aopc_del"), g("ins_auc"), f(d["sanity"]["rho_mean"]),
                         g("stability"), f(d["ms"]["mean"], 1)])
    L += ["## Table 3 – Explanation quality", "",
          (f"Cancer-positive test mosaics: n = {x['n_slides']} (KernelSHAP: n = {x['n_shap_slides']}). "
           f"Post-hoc methods explain ABMIL; rollout explains TransMIL; MorphSal is intrinsic to MorphSal-MIL "
           f"(same backbone, seed {cfg.mil.seeds[0]}).") if x else "", "",
          md_table(["Method", "MorphAlign@R ↑", "SMT ↑", "BLR ↓", "Region Coherence ↑", "Loc-IoU ↑", "Pointing ↑",
                    "AOPC-Del ↑", "Insertion AUC ↑", "Sanity ρ ↓", "Stability ρ ↑", "ms/slide"], rows), ""]

    # Table 4
    rows = []
    if c and x:
        cr = list(c["rows"].values())
        ab = next((r for r in cr if r["model"] == "abmil" and r["backbone"] == cr[-1]["backbone"]), None)
        mo = next((r for r in cr if r["model"] == "morphsal"), None)
        for b, name in enumerate(BINS):
            rows.append([name, f(ab["witness_auc"][b]) if ab else "–", f(mo["witness_auc"][b]) if mo else "–",
                         f(x["by_bin"].get("emb_gradcam", [None] * 4)[b]), f(x["by_bin"].get("morphsal", [None] * 4)[b])])
    L += ["## Table 4 – Witness-rate stratified", "", "AUC: positives of the bin vs all negatives (seed ensemble).", "",
          md_table(["Witness bin (tumor fraction)", "AUC (ABMIL)", "AUC (MorphSal)", "MorphAlign (GradCAM)",
                    "MorphAlign (MorphSal)"], rows), ""]

    # Table 5
    a = files["ablations"]
    rows = [[k, f(v["auc"]), f(v["morphalign"]), f(v["blr"])] for k, v in (a or {}).get("rows", {}).items()]
    L += ["## Table 5 – Ablations", "", "MorphSal-MIL; ablation rows use the ablation seeds; Full model uses all seeds.",
          "", md_table(["Variant", "AUC", "MorphAlign@R", "BLR"], rows), ""]

    # Table 6
    tr = files["trust"]
    rows = []
    if tr:
        lac = tr["conformal"]["lac"]
        ood = tr.get("ood", {})
        rob = tr.get("robustness", {})
        rows.append([tr["conformal"]["model"], f(lac["coverage"]), f(lac["avg_set_size"]), f(lac["deferral_rate"], 3),
                     f(ood.get("pooled_mahalanobis", {}).get("auroc")), f(ood.get("pooled_energy", {}).get("auroc")),
                     f(rob.get("auc_drop_hed005_morphsal"), 4)])
    L += ["## Table 6 – Trust layer", "", "Split conformal (LAC) at α = 0.1 calibrated on validation; OOD = pooled "
          "blur / JPEG-10 / pen marks / IHC-like / extreme stain sets (Mahalanobis on bag embeddings; energy on "
          "patches).", "",
          md_table(["Model", "Coverage@α=0.1", "Avg set size", "Deferral rate", "OOD AUROC (Mahalanobis)",
                    "OOD AUROC (energy)", "AUC drop under stain shift σ=0.05"], rows), ""]
    if tr and tr.get("ood"):
        sub = [[k, f(v["mahalanobis"]["auroc"]), f(v["mahalanobis"]["fpr_at_95tpr"]), f(v["energy"]["auroc"]),
                f(v["energy"]["fpr_at_95tpr"])] for k, v in tr["ood"]["per_type"].items()]
        L += ["Per OOD type:", "", md_table(["OOD set", "AUROC (Maha)", "FPR@95TPR (Maha)", "AUROC (energy)",
                                             "FPR@95TPR (energy)"], sub), ""]

    # Table 7
    b = files["biomarkers"]
    rows = [[f(b.get("tumor_fraction_mae"), 4), f(b.get("tumor_fraction_r")), f(b.get("tsr_accuracy")),
             f(b.get("til_r"))]] if b else []
    L += ["## Table 7 – Biomarkers (research use only)", "",
          md_table(["Tumor-fraction MAE", "Tumor-fraction r", "TSR accuracy", "TIL r"], rows), ""]

    # Table 8
    votes = arena_votes(resolve(cfg, "artifacts") / "app.db")
    if votes:
        st = arena_stats(votes)
        L += ["## Table 8 – Explanation Arena", "", f"{len(votes)} pairwise votes collected live in MorphSal Studio.", "",
              md_table(["Method", "Win-rate", "n votes", "Bradley–Terry log-strength"],
                       [[METHOD_LABELS.get(s["method"], s["method"]), f(s["win_rate"]), str(s["n_votes"]),
                         f(s["bt_strength"], 2)] for s in st]), ""]

    h = (files["headline"] or {}).get("values", {})
    L += ["## Headline numbers", "", "```"]
    for k in ["AUC_MORPHSAL", "AUC_ABMIL_M1", "MORPHALIGN_MORPHSAL", "MORPHALIGN_GRADCAM", "BLR_REDUCTION_PCT",
              "AOPC_MORPHSAL", "COVERAGE", "DEFERRAL_RATE", "OOD_AUROC", "TISSUE_ACC_PHIKON"]:
        v = h.get(k)
        L.append(f"{k} = {f(v, 1) if k == 'BLR_REDUCTION_PCT' else f(v, 4)}")
    L += ["```", "", "### Limitations", "",
          "- NCT-CRC-HE-100K has documented dataset-specific biases (Ignatov & Malivenko, 2024); therefore only the "
          "external CRC-VAL-HE-7K set is used for testing.",
          "- The 100K train/val split is patch-level (no patient IDs are available).",
          "- MosaicWSI slides are synthetic arrangements of real patches, not real whole-slide images.", "",
          f"*{DISCLAIMER}*", ""]
    return "\n".join(L)


def run(cfg, force: bool = False) -> Path:
    out = resolve(cfg, "results") / "RESULTS_FOR_REPORT.md"
    out.write_text(build(cfg), encoding="utf-8")
    log.info("wrote %s", out)
    return out


def run_with_figures(cfg, force: bool = False) -> None:
    from eval import figures

    figures.run(cfg)
    run(cfg, force)
    write_results(resolve(cfg, "results") / "figures_index.json",
                  {"figures": sorted(p.name for p in (resolve(cfg, "results") / "figures").glob("*.png"))}, cfg)


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run_with_figures(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
