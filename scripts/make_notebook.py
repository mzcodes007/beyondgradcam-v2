"""Generate kaggle/BeyondGradCAM_run_all.ipynb (a thin wrapper around kaggle/run_all.py)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip().splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip().splitlines(keepends=True)}


CELLS = [
    md("""
# BeyondGradCAM 2.0 — MorphSal pipeline (Kaggle runner)

**Before running:** Settings → *Accelerator: GPU T4*, *Internet: On*. Add data:
1. **NCT-CRC-HE-100K** and **CRC-VAL-HE-7K** (any Kaggle copies; folders are auto-discovered).
2. The **beyondgradcam-code** dataset (upload `dist/beyondgradcam_code.zip` made by `python scripts/make_kaggle_bundle.py`).

The runner is resumable: re-running skips finished stages, so after uploading a new code version
you can re-run everything and only new/changed stages execute (use `--force-stage NAME` to redo one).
"""),
    code("""
import os, shutil, glob, subprocess, sys
src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/kaggle/run_all.py', recursive=True)]
assert src, 'Attach the beyondgradcam-code dataset (dist/beyondgradcam_code.zip)'
CODE = '/kaggle/working/bgc'
shutil.copytree(src[0], CODE, dirs_exist_ok=True)   # refresh code, keep /kaggle/working/work
os.chdir(CODE); print('code from', src[0])
"""),
    code("!pip install -q -r requirements-kaggle.txt"),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    code("!python kaggle/run_all.py --budget fast"),
    md("## Key figures"),
    code("""
from IPython.display import Image, display, Markdown
for f in ['fig3_saliency_grid', 'fig6_witness_rate', 'fig4_deletion_insertion', 'fig5_reliability',
          'fig7_ablation', 'fig8_conformal_risk_coverage']:
    p = f'/kaggle/working/results/figures/{f}.png'
    if os.path.exists(p):
        display(Markdown(f'**{f}**')); display(Image(p, width=900))
"""),
    code("""
p = '/kaggle/working/results/RESULTS_FOR_REPORT.md'
if os.path.exists(p): display(Markdown(open(p).read()))
"""),
    md("## Download artifacts\nDownload `artifacts.zip` (and `results.zip`) from the Output panel, or use the links below."),
    code("""
from IPython.display import FileLink
os.chdir('/kaggle/working')
if os.path.exists('results'): shutil.make_archive('results', 'zip', '.', 'results')
for f in ['artifacts.zip', 'results.zip']:
    if os.path.exists(f): print(f, round(os.path.getsize(f)/1e6, 1), 'MB'); display(FileLink(f))
"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "kaggle" / "BeyondGradCAM_run_all.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
