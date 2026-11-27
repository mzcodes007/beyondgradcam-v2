"""Research-use biomarkers predicted from the tissue-head map (+ MorphSal tumor-fraction head),
compared with ground truth from the MosaicWSI tissue map. Not validated for clinical use."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

from data.mosaic import slide_biomarkers

EXPLAIN = {
    "tumor_fraction": "Share of tissue (excluding background) that is tumor epithelium. In practice used to "
                      "judge whether a sample has enough tumor for molecular testing.",
    "tsr": "Tumor–stroma ratio: stroma / (stroma + tumor) around the tumor. Stroma-high (> 0.5) tumors are "
           "associated with worse outcomes in colorectal cancer.",
    "til": "Fraction of cells bordering the tumor that are lymphocytes. More tumor-infiltrating lymphocytes "
           "generally indicates a stronger immune response and better prognosis.",
}


def predicted(tissue_probs: np.ndarray, G: int, frac_head: float | None, tsr_radius: int = 2) -> dict:
    """Biomarkers from a predicted tissue map (argmax of the tissue head)."""
    pmap = np.asarray(tissue_probs).argmax(-1).reshape(G, G)
    bm = slide_biomarkers(pmap, tsr_radius)
    return {"tumor_fraction_map": bm["tumor_fraction"], "tumor_fraction_pred": frac_head if frac_head is not None
            else bm["tumor_fraction"], "tsr_pred": bm["tsr"], "tsr_high_pred": bm["tsr_high"],
            "til_pred": bm["til_score"], "pred_map": pmap.tolist()}


def _r(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(pearsonr(a, b).statistic)


def evaluate(slides: list[dict], preds: list[dict]) -> dict:
    gt_f = np.array([s["tumor_fraction"] for s in slides])
    pr_f = np.array([p["tumor_fraction_pred"] for p in preds])
    pr_fm = np.array([p["tumor_fraction_map"] for p in preds])
    tsr = [(s["tsr_high"], p["tsr_high_pred"]) for s, p in zip(slides, preds)
           if s["tsr_high"] is not None and p["tsr_high_pred"] is not None]
    til = [(s["til_score"], p["til_pred"]) for s, p in zip(slides, preds)
           if s["til_score"] is not None and p["til_pred"] is not None]
    return {
        "tumor_fraction_mae": float(np.abs(gt_f - pr_f).mean()),
        "tumor_fraction_r": _r(gt_f, pr_f),
        "tumor_fraction_map_mae": float(np.abs(gt_f - pr_fm).mean()),
        "tumor_fraction_map_r": _r(gt_f, pr_fm),
        "tsr_accuracy": float(np.mean([a == b for a, b in tsr])) if tsr else float("nan"),
        "tsr_n": len(tsr),
        "til_r": _r(*zip(*til)) if len(til) >= 3 else float("nan"),
        "til_n": len(til),
        "n_slides": len(slides),
    }
