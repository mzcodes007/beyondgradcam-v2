"""Shared figure style: colour-blind-safe palette, SMOKE watermark, PNG(300dpi)+SVG saving."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from core.provenance import SMOKE_WATERMARK  # noqa: E402

OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
METHOD_COLORS = {
    "attention": "#56B4E9", "emb_gradcam": "#E69F00", "emb_gradcampp": "#F0E442", "ig": "#CC79A7",
    "kernelshap": "#999999", "rollout": "#0072B2", "morphsal": "#D55E00",
}
METHOD_LABELS = {
    "attention": "Raw ABMIL attention", "emb_gradcam": "Emb-GradCAM", "emb_gradcampp": "Emb-GradCAM++",
    "ig": "Integrated Gradients", "kernelshap": "KernelSHAP", "rollout": "TransMIL rollout",
    "morphsal": "MorphSal (ours)",
}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "axes.prop_cycle": matplotlib.cycler(color=OKABE), "figure.dpi": 110,
    "savefig.bbox": "tight",
})


def title(fig, text: str, smoke: bool) -> None:
    fig.suptitle(f"{text}\n[{SMOKE_WATERMARK}]" if smoke else text, fontsize=11,
                 color="#B00020" if smoke else "black")


def watermark(fig, smoke: bool) -> None:
    if smoke:
        fig.text(0.5, 0.5, "SMOKE TEST\nNOT REAL RESULTS", ha="center", va="center", fontsize=40,
                 color="red", alpha=0.12, rotation=25, transform=fig.transFigure, zorder=100)


def save(fig, out_dir: Path, name: str, smoke: bool) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    watermark(fig, smoke)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    return out_dir / f"{name}.png"
