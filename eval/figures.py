"""All report figures (fig1–fig10). Each reads only results JSON / cached artifacts produced by
real runs; a figure whose inputs are missing is skipped with a warning (never faked)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import read_results
from core.tissue import CLASSES
from data.mosaic import load_jsonl
from data.render import TISSUE_COLORS, render_mosaic, tissue_rgb
from eval.plotstyle import METHOD_COLORS, METHOD_LABELS, plt, save, title

log = get_logger("figures")


def _smoke(cfg) -> bool:
    return bool(cfg.is_smoke)


def fig1_architecture(cfg, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    boxes = [
        (0.1, "MosaicWSI\nG×G H&E patches\n+ GT tissue map", "#F5F5F5"),
        (1.55, "Frozen backbone\n(Phikon ViT-B)\nH ∈ ℝ^{N×768}", "#56B4E9"),
        (3.0, "Tissue head\np_i ∈ Δ⁹\n(morphology prior)", "#009E73"),
        (4.45, "JS-gated GAT ×2\ng_ij = exp(−JS(p_i,p_j)/τ)", "#E69F00"),
        (5.9, "Gated attention\n+ β·W_p p_i\na = softmax", "#D55E00"),
        (7.35, "Concept bottleneck\nc = σ(CZ) ∈ [0,1]⁹\n+ residual r ∈ ℝ¹⁶", "#CC79A7"),
        (8.8, "Heads: cancer y,\ntumor fraction,\nconcepts", "#0072B2"),
    ]
    for x, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.4), 1.3, 1.35, boxstyle="round,pad=0.05", fc=col, ec="black",
                                    alpha=0.85, lw=0.8))
        ax.text(x + 0.65, 2.07, txt, ha="center", va="center", fontsize=7.5,
                color="white" if col in ("#0072B2", "#D55E00") else "black")
    for i in range(len(boxes) - 1):
        ax.annotate("", (boxes[i + 1][0] - 0.02, 2.07), (boxes[i][0] + 1.33, 2.07),
                    arrowprops={"arrowstyle": "->", "lw": 1.2})
    ax.text(5.5, 0.85, "L = L_ce + λ_bc·L_bc (boundary consistency, ours) + λ_tv·L_tv + λ_cpt·L_concept "
            "+ λ_frac·L_frac + λ_inst·L_inst", ha="center", fontsize=8.5)
    ax.text(5.5, 0.35, "Trust layer: temperature scaling · split conformal (defer) · ensembles · "
            "Mahalanobis/energy OOD   |   XAI: MorphSal map, concepts, prototypes, counterfactual",
            ha="center", fontsize=8, color="#444")
    title(fig, "Fig. 1 – MorphSal-MIL architecture", False)
    return save(fig, out, "fig1_architecture", False)


def fig2_mosaic_example(cfg, out: Path) -> Path | None:
    work = resolve(cfg, "work")
    f = work / "mosaics" / "test.jsonl"
    if not f.exists():
        log.warning("fig2: no mosaics yet")
        return None
    slides = load_jsonl(f)
    idx = pd.read_parquet(work / "index_val7k.parquet")
    cancer = sorted([s for s in slides if s["label"]], key=lambda s: -s["tumor_fraction"])
    benign = [s for s in slides if not s["label"]]
    picks = [cancer[len(cancer) // 3], benign[0]] if cancer and benign else slides[:2]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4))
    for row, s in enumerate(picks):
        axes[row, 0].imshow(render_mosaic(s, idx, 48))
        axes[row, 1].imshow(tissue_rgb(np.array(s["tissue_map"])), interpolation="nearest")
        lab = "Cancer" if s["label"] else "Benign"
        extra = (f"tumor frac {s['tumor_fraction']:.1%}, TSR {s['tsr']:.2f}, TIL {s['til_score'] or 0:.2f}"
                 if s["label"] else "no tumor (contains stroma/debris by design)")
        axes[row, 0].set_title(f"{s['id']} — {lab}", fontsize=9)
        axes[row, 1].set_title(f"GT tissue map — {extra}", fontsize=8)
        for a in axes[row]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    fig.legend(handles=[Patch(color=TISSUE_COLORS[c], label=c) for c in CLASSES], loc="lower center", ncol=9,
               fontsize=8, frameon=False)
    title(fig, "Fig. 2 – MosaicWSI pseudo-slides with ground-truth tissue maps", _smoke(cfg))
    return save(fig, out, "fig2_mosaic_example", _smoke(cfg))


def _res(cfg, name):
    return read_results(resolve(cfg, "results") / f"{name}.json")


def fig3_saliency_grid(cfg, out: Path) -> Path | None:
    work = resolve(cfg, "work")
    f = work / "xai" / "maps.npz"
    x = _res(cfg, "xai_metrics")
    if not f.exists() or not x:
        return None
    z = np.load(f)
    methods = [m for m in METHOD_LABELS if f"map_{m}" in z.files]
    slides = {s["id"]: s for s in load_jsonl(work / "mosaics" / "test.jsonl")}
    idx = pd.read_parquet(work / "index_val7k.parquet")
    n_ok = min(x["n_shap_slides"], len(z["ids"]))
    pool = [j for j in range(n_ok)] or list(range(min(4, len(z["ids"]))))
    by_bin: dict[int, int] = {}
    for j in pool:
        by_bin.setdefault(slides[str(z["ids"][j])]["witness_bin"], j)
    picks = (list(by_bin.values()) + [j for j in pool if j not in by_bin.values()])[:4]
    cols = 2 + len(methods)
    fig, axes = plt.subplots(len(picks), cols, figsize=(1.7 * cols, 1.8 * len(picks) + 0.6), squeeze=False)
    for r, j in enumerate(picks):
        s = slides[str(z["ids"][j])]
        axes[r, 0].imshow(render_mosaic(s, idx, 24))
        axes[r, 1].imshow(tissue_rgb(np.array(s["tissue_map"])), interpolation="nearest")
        axes[r, 0].set_ylabel(f"bin {s['witness_bin'] + 1}\n{s['tumor_fraction']:.1%} tumor", fontsize=7)
        tum = np.array(s["tissue_map"]) == CLASSES.index("TUM")
        for c, m in enumerate(methods):
            ax = axes[r, 2 + c]
            mp = z[f"map_{m}"][j]
            if np.isnan(mp).all():
                ax.text(0.5, 0.5, "n/a", ha="center", va="center")
            else:
                ax.imshow(mp, cmap="inferno", interpolation="nearest")
                ax.contour(tum, levels=[0.5], colors="cyan", linewidths=0.8)
        for c in range(cols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].grid(False)
            if r == 0:
                axes[r, c].set_title((["Mosaic", "GT tissue"] + [METHOD_LABELS[m] for m in methods])[c], fontsize=7)
    title(fig, "Fig. 3 – Saliency maps on test mosaics (cyan = GT tumor boundary)", _smoke(cfg))
    return save(fig, out, "fig3_saliency_grid", _smoke(cfg))


def fig4_deletion_insertion(cfg, out: Path) -> Path | None:
    x = _res(cfg, "xai_metrics")
    if not x:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    for m, d in x["methods"].items():
        xs = np.linspace(0, 100, len(d["deletion_curve"]))
        kw = {"color": METHOD_COLORS[m], "lw": 2.4 if m == "morphsal" else 1.2}
        a.plot(xs, d["deletion_curve"], label=f"{METHOD_LABELS[m]} (AOPC {d['aopc_del']['mean']:.3f})", **kw)
        b.plot(xs, d["insertion_curve"], label=f"{METHOD_LABELS[m]} (AUC {d['ins_auc']['mean']:.3f})", **kw)
    a.set(xlabel="% most-salient patches removed", ylabel="P(cancer)", title="Deletion (MoRF) — lower is better")
    b.set(xlabel="% most-salient patches inserted", ylabel="P(cancer)", title="Insertion — higher is better")
    a.legend(fontsize=6)
    b.legend(fontsize=6)
    title(fig, "Fig. 4 – Faithfulness", _smoke(cfg))
    return save(fig, out, "fig4_deletion_insertion", _smoke(cfg))


def fig5_reliability(cfg, out: Path) -> Path | None:
    c = _res(cfg, "cls_metrics")
    if not c or "reliability" not in c:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, k in zip(axes, ["before", "after"]):
        rel = c["reliability"][k]
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.bar(rel["mean_pred"], rel["frac_pos"], width=0.05, alpha=0.7, color="#0072B2", edgecolor="black")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(cancer)", ylabel="Observed cancer rate",
               title=f"{k.capitalize()} temperature scaling")
    mo = next((r for r in c["rows"].values() if r["model"] == "morphsal"), None)
    if mo:
        fig.text(0.5, -0.02, f"MorphSal-MIL ECE: {mo['agg']['ece_before_ts']['mean']:.3f} → {mo['agg']['ece']['mean']:.3f}",
                 ha="center")
    title(fig, "Fig. 5 – Reliability diagrams (MorphSal-MIL, seed 0)", _smoke(cfg))
    return save(fig, out, "fig5_reliability", _smoke(cfg))


def fig6_witness_rate(cfg, out: Path) -> Path | None:
    c, x = _res(cfg, "cls_metrics"), _res(cfg, "xai_metrics")
    if not c:
        return None
    rows = list(c["rows"].values())
    prim = rows[-1]["backbone"]
    labels = ["1 patch–1%", "1–5%", "5–15%", "15–40%"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    for r in rows:
        if r["backbone"] == prim or r["model"] == "abmil":
            a.plot(labels, r["witness_auc"], marker="o", lw=2.4 if r["model"] == "morphsal" else 1.2,
                   label=f"{r['model']} ({r['backbone']})")
    a.set(ylabel="AUC (bin positives vs all negatives)", xlabel="Tumor fraction (witness rate)", title="Detection")
    a.legend(fontsize=7)
    if x:
        for m in ["emb_gradcam", "attention", "morphsal"]:
            if m in x["by_bin"]:
                b.plot(labels, x["by_bin"][m], marker="o", color=METHOD_COLORS[m], label=METHOD_LABELS[m],
                       lw=2.4 if m == "morphsal" else 1.2)
        b.set(ylabel="MorphAlign@R", xlabel="Tumor fraction (witness rate)", title="Localisation", ylim=(0, 1.02))
        b.legend(fontsize=7)
    title(fig, "Fig. 6 – Needle-in-a-haystack: performance by witness rate", _smoke(cfg))
    return save(fig, out, "fig6_witness_rate", _smoke(cfg))


def fig7_ablation(cfg, out: Path) -> Path | None:
    a = _res(cfg, "ablations")
    if not a or not a["rows"]:
        return None
    names = list(a["rows"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.45 * len(names) + 1.5), sharey=True)
    for ax, k, lab in zip(axes, ["auc", "morphalign", "blr"], ["AUC ↑", "MorphAlign@R ↑", "BLR ↓"]):
        vals = [a["rows"][n][k] for n in names]
        ax.barh(names, vals, color=["#D55E00"] + ["#56B4E9"] * (len(names) - 1))
        ax.set_title(lab)
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            if v == v:
                ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    title(fig, "Fig. 7 – MorphSal-MIL ablations", _smoke(cfg))
    return save(fig, out, "fig7_ablation", _smoke(cfg))


def fig8_conformal_risk_coverage(cfg, out: Path) -> Path | None:
    t = _res(cfg, "trust")
    if not t:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    keys = ["coverage", "avg_set_size", "deferral_rate"]
    w = 0.35
    for i, meth in enumerate(["lac", "aps"]):
        a.bar(np.arange(3) + i * w, [t["conformal"][meth][k] for k in keys], w, label=meth.upper())
    a.axhline(1 - t["conformal"]["alpha"], color="gray", ls="--", lw=1)
    a.set_xticks(np.arange(3) + w / 2, ["Coverage", "Avg set size", "Deferral rate"])
    a.set_title(f"Split conformal, α = {t['conformal']['alpha']}")
    a.legend()
    for k, rc in t["uncertainty"]["risk_coverage"].items():
        b.plot(rc["coverage"], rc["risk"], label=f"{k} (AURC {rc['aurc']:.3f})")
    b.set(xlabel="Coverage", ylabel="Risk (error rate)", title="Selective prediction")
    b.legend(fontsize=7)
    title(fig, "Fig. 8 – Conformal deferral and risk–coverage", _smoke(cfg))
    return save(fig, out, "fig8_conformal_risk_coverage", _smoke(cfg))


def fig9_ood_hist(cfg, out: Path) -> Path | None:
    t = _res(cfg, "trust")
    if not t or "ood" not in t:
        return None
    per = t["ood"]["per_type"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    first = next(iter(per.values()))
    allv = np.concatenate([first["hist"]["id"]] + [v["hist"]["ood"] for v in per.values()])
    bins = np.logspace(np.log10(max(allv.min(), 1e-3)), np.log10(allv.max() + 1e-9), 40)
    ax.hist(first["hist"]["id"], bins=bins, alpha=0.6, label="in-distribution (clean test)", color="#009E73")
    for k, v in per.items():
        ax.hist(v["hist"]["ood"], bins=bins, histtype="step", lw=1.5,
                label=f"{k} (AUROC {v['mahalanobis']['auroc']:.3f})")
    ax.set_xscale("log")
    ax.set(xlabel="Mahalanobis distance of bag embedding", ylabel="# slides")
    ax.legend(fontsize=7)
    title(fig, "Fig. 9 – OOD detection", _smoke(cfg))
    return save(fig, out, "fig9_ood_hist", _smoke(cfg))


def fig10_concepts_example(cfg, out: Path) -> Path | None:
    import torch

    from features.store import available
    from train.bags import load_bagset
    from train.train_mil import RunSpec, load_model
    from xai.concepts import concept_waterfall

    _, prim = available(cfg)
    spec = RunSpec(prim, "morphsal", int(cfg.mil.seeds[0]))
    if not (spec.dir(cfg) / "model.pt").exists():
        return None
    model = load_model(cfg, spec)
    bs = load_bagset(cfg, prim, "test")
    with torch.no_grad():
        logits = model(*bs.batch(torch.arange(len(bs))))["logit"].numpy()
    y = bs.y.numpy()
    cand = np.flatnonzero((y == 1) & (logits > 0))
    i = int(cand[np.argsort(-np.array([bs.slides[k]["tumor_fraction"] for k in cand]))[len(cand) // 2]]) if len(cand) else 0
    wf = concept_waterfall(model, *bs.batch(torch.tensor([i])))
    if not wf.get("available"):
        return None
    items = [("bias", wf["bias"])] + [(c["concept"], c["contribution"]) for c in wf["concepts"]] + [("residual", wf["residual"])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    run_ = 0.0
    for k, (_n, v) in enumerate(items):
        ax.bar(k, v, bottom=run_, color="#D55E00" if v > 0 else "#0072B2")
        run_ += v
    ax.bar(len(items), run_, color="black")
    ax.set_xticks(range(len(items) + 1), [n for n, _ in items] + ["logit"], rotation=30)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("Contribution to cancer logit (c_k · w_k)")
    title(fig, f"Fig. 10 – Concept waterfall for {bs.slides[i]['id']} (P = {1 / (1 + np.exp(-wf['logit'])):.2f})",
          _smoke(cfg))
    return save(fig, out, "fig10_concepts_example", _smoke(cfg))


FIGURES = [fig1_architecture, fig2_mosaic_example, fig3_saliency_grid, fig4_deletion_insertion, fig5_reliability,
           fig6_witness_rate, fig7_ablation, fig8_conformal_risk_coverage, fig9_ood_hist, fig10_concepts_example]


def run(cfg) -> list[str]:
    out = resolve(cfg, "results") / "figures"
    made = []
    for fn in FIGURES:
        try:
            p = fn(cfg, out)
            if p:
                made.append(str(p))
        except Exception as e:  # noqa: BLE001 - a missing input must not kill other figures
            log.warning("%s skipped: %s: %s", fn.__name__, type(e).__name__, e)
    log.info("figures written: %d", len(made))
    return made


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    run(config_from_args(p.parse_args()))


if __name__ == "__main__":
    main()
