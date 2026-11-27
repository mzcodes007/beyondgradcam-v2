# Datasheet — data used by BeyondGradCAM 2.0

## Sources
| Dataset | Content | Role |
|---|---|---|
| **NCT-CRC-HE-100K** (Kather et al., 2018) | 100,000 non-overlapping H&E patches, 224×224 px at 0.5 µm/px, from 86 slides (NCT Biobank / UMM pathology archive). 9 tissue classes. Macenko-normalised by the authors. | Training (85%) and validation (15%) pools, patch-level split |
| **CRC-VAL-HE-7K** (Kather et al., 2018) | 7,180 patches from 50 patients, with no patient overlap with 100K | **The only test set reported** |

Tissue classes: ADI (adipose), BACK (background), DEB (debris/necrosis), LYM (lymphocytes), MUC (mucus), MUS (smooth muscle), NORM (normal colonic mucosa), STR (cancer-associated stroma), TUM (colorectal adenocarcinoma epithelium).

Both datasets are CC-BY 4.0 (Zenodo record 1214456). On Kaggle they are attached as public datasets, and `data/discover.py` finds them automatically.

## MosaicWSI (derived pseudo-slides)
- A G×G grid (default 16×16 = 256 patches). The layout comes from K ∈ [6, 14] Voronoi regions, filled by a tissue grammar:
  - **Cancer slides:** 1–3 tumor regions, each with a stroma ring (p = 0.7). Lymphocytes sit at the invasive margin (p = 0.4); necrosis appears inside large tumors and mucin near tumor. Background appears only at the border.
  - **Benign slides:** no tumor. Stroma and debris occur at rates matched to cancer slides (**anti-shortcut rule**), so stroma alone cannot reveal cancer.
  - **Witness-rate schedule:** tumor fraction is drawn so that each quarter of cancer slides falls in one range: 1 patch–1%, 1–5%, 5–15% or 15–40%. The smallest cases are isolated tumor patches embedded in stroma.
- Every cell is a real patch of the assigned class, sampled without replacement within a slide. Patches are referenced by id and never copied.
- **Splits:** train mosaics use the 85% pool, val mosaics the 15% pool, and **test mosaics use only CRC-VAL-HE-7K**.
- **Labels and biomarkers** are derived from the ground-truth map: label, tumor fraction, tumor–stroma ratio within 2 cells of tumor, and the TIL-proximity fraction.

## Perturbed copies (robustness and OOD)
Each is a deterministic per-patch perturbation of the 7K test patches:
- **Robustness:** HED jitter σ ∈ {0.02, 0.05, 0.10}, mild blur, and JPEG at q = 30.
- **OOD:** heavy blur, JPEG at q = 10, synthetic pen marks, an IHC-like colour transform, and an extreme stain shift.

## Known issues
- Ignatov & Malivenko (2024) document dataset-specific biases in NCT-CRC-HE-100K, so external testing is essential.
- No patient identifiers are available for 100K, so leakage between our train and val pools is possible. Val is used only for early stopping, temperature scaling and conformal calibration.
- MosaicWSI layouts are synthetic. Spatial statistics differ from real slides.

## Personal data
None. Patches are de-identified tissue images released for research.
