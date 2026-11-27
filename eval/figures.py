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


FIGURES = [fig1_architecture, fig2_mosaic_example]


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
