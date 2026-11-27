# BeyondGradCAM 2.0 — MorphSal Studio

**A pathology copilot that classifies colorectal cancer from H&E "slides" and explains itself in the pathologist's own language.** It provides morphology-aligned saliency, tissue-concept attributions, prototype evidence, calibrated uncertainty with conformal *defer-to-pathologist* sets, OOD warnings, and research-use biomarkers, all in a deep-zoom web viewer.

> **Research use only – not for clinical diagnosis.** Course CSET343 · team **MorphSal**: Mukund Zharotia, Rishi Singh Gurjar, Vihan Poonia.

![viewer](docs/screenshots/viewer.png)

## Research contributions
1. **MorphSal-MIL**: graph-attention MIL with Jensen–Shannon *morphology gates* on the patch grid, a morphology prior in the attention pooling, and a hybrid tissue-concept bottleneck.
2. **Boundary-Consistency loss (L_bc)**: penalises attention that bleeds across tissue boundaries.
3. **MorphAlign@R**: R-precision of saliency against the tumor morphology, with SMT, boundary leakage rate, region coherence, IoU and pointing.
4. **MosaicWSI**: pseudo-slides with ground-truth tissue maps, a tissue grammar, an anti-shortcut rule and a witness-rate schedule down to a single tumor patch.
5. A full comparison against attention, Emb-GradCAM/++, Integrated Gradients, KernelSHAP and TransMIL rollout, covering faithfulness (AOPC, insertion), sanity checks and stability.

All numbers live in **`results/RESULTS_FOR_REPORT.md`** (Tables 1–8 + headline numbers) and the Benchmark Dashboard. They are always read from `results/*.json`, never typed by hand. Smoke-test output is watermarked **SMOKE TEST – NOT REAL RESULTS** everywhere.

## Quick start (local, Windows/macOS/Linux)
```bash
python tasks.py setup          # pip deps + npm install   (Linux/macOS: make setup)
python tasks.py smoke          # end-to-end on synthetic data, ~5 min CPU, watermarked
python tasks.py test           # 38 tests: mosaic grammar, L_bc, metrics on toy maps, conformal coverage, API
python tasks.py dev            # API :8000 + web :3000  → http://localhost:3000
```

## Real results on Kaggle (GPU T4)
1. `python tasks.py bundle` creates `dist/beyondgradcam_code.zip`. Upload it as a Kaggle dataset (e.g. `beyondgradcam-code`).
2. Create a notebook from `kaggle/BeyondGradCAM_run_all.ipynb`. In Settings, choose **Accelerator: GPU T4** and **Internet: On**. Attach **NCT-CRC-HE-100K**, **CRC-VAL-HE-7K** and the code dataset.
3. Run all cells. That runs `python kaggle/run_all.py --budget fast` (target under ~75 min). Stages are resumable, so re-running skips finished work.
4. Download `artifacts.zip` (and `results.zip`) from the output panel, then run locally:
   ```bash
   python tasks.py demo path/to/artifacts.zip   # installs artifacts, starts API + web in DEMO_MODE
   ```
   The red SMOKE banner disappears once real artifacts are installed.

Budgets: `smoke` (CPU, synthetic, watermarked) · `fast` (`vits_in` + `phikon`, 4 MIL models × 3 seeds, ablations, KernelSHAP on 40 slides) · `full` (+ `phikon_v2`, 5 seeds, 3-seed ablations).

## Studio screens
| | |
|---|---|
| **Case Library**: curated external-test cases including honest failures | ![library](docs/screenshots/library.png) |
| **Compare mode**: synced curtain view (GradCAM vs MorphSal) | ![compare](docs/screenshots/viewer_compare.png) |
| **Patch inspector**: pixel CAMs, tissue head, "this looks like that" prototypes, feedback | ![inspector](docs/screenshots/inspector.png) |
| **Benchmark Dashboard**: interactive Tables 2–7 and figures | ![bench](docs/screenshots/benchmarks.png) |
| **Explanation Arena**: blind pairwise user study with live Bradley–Terry | ![arena](docs/screenshots/arena.png) |

Also included: **Analyze** (upload 1–64 patches or a ZIP, with SSE progress), **Feedback** (active-learning queue and CSV export), PDF reports, and *Clinician / Researcher / Teaching* modes. The **Model Card / Datasheet** pages render [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and [docs/DATASHEET.md](docs/DATASHEET.md).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the system design and [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 6-minute live demo.

## Repository layout
```
configs/      default.yaml + budgets/{smoke,fast,full}.yaml
core/         config, provenance (stamped results), logging, tissue constants
data/         discover, MosaicWSI generator, stain ops, synthetic patches, rendering
features/     cached embedding extraction + access
models/       backbones, tissue head, ABMIL / CLAM-SB / TransMIL, MorphSal-MIL, losses
train/        tissue head + MIL training (multi-seed, ablations)
xai/          slide methods, pixel CAMs, concepts, prototypes, counterfactuals, narrative, case pipeline
trust/        temperature scaling, conformal, uncertainty, OOD
biomarkers/   tumor fraction, TSR, TIL proximity
eval/         metrics, sanity checks, run_eval, report tables, figures, arena stats
kaggle/       run_all.py + notebook
scripts/      demo-case builder, pack/install artifacts, ONNX export, screenshots, Kaggle bundle
api/          FastAPI backend          web/  Next.js 14 frontend         tests/  pytest
```

## Optional grounded LLM narrative
Set `ANTHROPIC_API_KEY` (model: `MORPHSAL_LLM_MODEL`, default `claude-sonnet-5-5`). Only structured evidence is sent, and the output must follow a JSON schema. Sentences citing numbers absent from the evidence are rejected. Any failure falls back to the deterministic template.

## Limitations
MosaicWSI slides are synthetic arrangements of real patches, not real WSIs. NCT-CRC-HE-100K has known dataset biases (Ignatov & Malivenko, 2024), so only the external CRC-VAL-HE-7K set is reported. The 100K split is patch-level because no patient IDs are available. Docker files are provided but were not tested on the development machine.
