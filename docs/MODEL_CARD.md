# Model Card — MorphSal-MIL (BeyondGradCAM 2.0)

> **Research use only – not for clinical diagnosis.**

## Model details
- **Name:** MorphSal-MIL, part of MorphSal Studio (BeyondGradCAM 2.0).
- **Team:** MorphSal (CSET343): Mukund Zharotia, Rishi Singh Gurjar, Vihan Poonia.
- **Type:** Multiple-instance learning (MIL) aggregator over frozen patch embeddings, for slide-level binary classification (colorectal adenocarcinoma vs benign), with intrinsic explanations.
- **Backbone (default):** Phikon (owkin/phikon, ViT-B/16, iBOT pre-trained on TCGA), frozen. Baseline: ViT-S/16 ImageNet-21k (timm).
- **Components:**
  1. a 9-class tissue head on frozen embeddings, which supplies the morphology prior *p_i*;
  2. two graph-attention layers on the 8-neighbour patch grid, with edge gate *g_ij = exp(−JS(p_i, p_j)/τ)*;
  3. gated attention pooling with a morphology prior term;
  4. a hybrid concept bottleneck (9 tissue concepts + 16-d residual), plus a tumor-fraction head.
- **Training objective:** BCE + Boundary-Consistency loss (*L_bc*, ours) + graph TV + concept BCE + tumor-fraction smooth-L1 (CLAM-style instance loss for the CLAM-SB baseline).
- **Trust layer:** temperature scaling; split-conformal prediction (LAC, α = 0.10) that defers to a pathologist when the set is not a single label; a seed ensemble and MC-dropout; Mahalanobis OOD detection (bag embedding) and energy-score OOD detection (patch tissue head).

## Intended use
- Teaching and research demonstrations of **morphology-aligned explainability** for computational pathology.
- Benchmarking saliency methods against ground-truth tissue maps (MosaicWSI, MorphAlign@R metric).
- A pathologist-in-the-loop user study (Explanation Arena) and feedback collection.

## Out-of-scope use
- **Any clinical decision, diagnosis, triage or prognosis.** The model was never validated on real whole-slide images, patients or prospective data.
- Tissues other than colorectal H&E, other stains (IHC, frozen sections), other magnifications.
- Biomarker outputs (tumor fraction, tumor–stroma ratio, TIL proximity) are **illustrative research estimates**, not validated measurements.

## Data
See [DATASHEET.md](DATASHEET.md). Training uses NCT-CRC-HE-100K (85/15 patch-level split). Testing uses only **CRC-VAL-HE-7K**, a patient-disjoint external cohort, arranged into MosaicWSI pseudo-slides.

## Metrics
All numbers are produced by the pipeline and written to `results/*.json`. **They are reported in `results/RESULTS_FOR_REPORT.md` and the Benchmark Dashboard, not in this card**, so they cannot drift from the actual run. Reported metrics:
- **Classification:** AUC with 95% bootstrap CI, AUPRC, balanced accuracy, sensitivity at 95% specificity, Brier score, ECE before and after temperature scaling, a paired bootstrap test against ABMIL, and witness-rate-stratified AUC.
- **Explanations:** MorphAlign@R, saliency mass on tumor, boundary leakage rate, region coherence, localisation IoU, pointing game, deletion AOPC, insertion AUC, a model-randomisation sanity check, stain-shift stability and runtime.
- **Trust:** conformal coverage, set size and deferral rate; OOD AUROC and FPR@95TPR; AUC drop under stain shift.

A run made with `--budget smoke` is flagged **SMOKE TEST – NOT REAL RESULTS** everywhere it appears.

## Limitations and ethical considerations
- **Synthetic slide layout:** MosaicWSI tiles real patches into Voronoi layouts with a tissue grammar. Real WSIs have continuous morphology, artefacts and scanner variation that the mosaics do not capture.
- **Dataset bias:** NCT-CRC-HE-100K has documented dataset-specific biases (Ignatov & Malivenko, 2024), so we report only on the external 7K set.
- **No patient IDs** exist for the 100K set, so its train/val split is patch-level.
- **Explanations can mislead:** a plausible saliency map does not prove that the model reasons correctly. That is why the system reports faithfulness and sanity checks, and shows failure cases openly.
- **Automation bias:** the UI shows calibrated uncertainty, conformal deferral and OOD warnings, and always displays the research-use disclaimer.
- **LLM narrative (optional):** the model receives only structured evidence, and any sentence that cites a number absent from that evidence is rejected. The default is a deterministic template.

## Caveats and recommendations
Treat every output as a research artefact. Before any real-world use, the system would need validation on real WSIs from multiple centres, a reader study with pathologists, and regulatory review.
