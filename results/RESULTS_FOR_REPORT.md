# BeyondGradCAM 2.0 — Results for report

Budget `fast` · git `unknown` · seed 42 · generated 2026-11-27T06:38:03+00:00. Every value below is read from `results/*.json`.

## Table 1 – Tissue classification (9-class, CRC-VAL-HE-7K)

| Backbone | Accuracy | Macro-F1 |
|---|---|---|
| vits_in (mlp head) | 0.933 | 0.907 |

## Table 2 – Slide-level cancer detection

Test: 300 MosaicWSI slides built only from CRC-VAL-HE-7K (patient-disjoint from training). mean ± std over seeds; 95% CI = bootstrap (500×) of the seed-ensembled probabilities. ECE after temperature scaling fitted on validation.

| Model | AUC [95% CI] | AUPRC | Bal. Acc | Sens@95%Spec | ECE (after TS) | Brier |
|---|---|---|---|---|---|---|
| ABMIL (ViT-S ImageNet, M1 baseline) | 0.956 ± 0.000 [0.936, 0.973] | 0.962 ± 0.000 | 0.737 ± 0.000 | 0.813 ± 0.000 | 0.163 ± 0.000 | 0.174 ± 0.000 |
| ABMIL (ViT-S ImageNet) | 0.956 ± 0.000 [0.936, 0.973] | 0.962 ± 0.000 | 0.737 ± 0.000 | 0.813 ± 0.000 | 0.163 ± 0.000 | 0.174 ± 0.000 |
| TransMIL (ViT-S ImageNet) | 0.976 ± 0.000 [0.959, 0.989] | 0.981 ± 0.000 | 0.770 ± 0.000 | 0.907 ± 0.000 | 0.135 ± 0.000 | 0.168 ± 0.000 |
| CLAM-SB (ViT-S ImageNet) | 0.962 ± 0.000 [0.943, 0.977] | 0.969 ± 0.000 | 0.747 ± 0.000 | 0.827 ± 0.000 | 0.158 ± 0.000 | 0.173 ± 0.000 |
| MorphSal-MIL (ViT-S ImageNet) | 0.989 ± 0.000 [0.978, 0.996] | 0.991 ± 0.000 | 0.947 ± 0.000 | 0.960 ± 0.000 | 0.023 ± 0.000 | 0.044 ± 0.000 |

Paired bootstrap, MorphSal-MIL vs ABMIL (same backbone): ΔAUC = 0.0326, p = 0.0000 (500 resamples).

## Table 3 – Explanation quality

Cancer-positive test mosaics: n = 100 (KernelSHAP: n = 15). Post-hoc methods explain ABMIL; rollout explains TransMIL; MorphSal is intrinsic to MorphSal-MIL (same backbone, seed 42).

| Method | MorphAlign@R ↑ | SMT ↑ | BLR ↓ | Region Coherence ↑ | Loc-IoU ↑ | Pointing ↑ | AOPC-Del ↑ | Insertion AUC ↑ | Sanity ρ ↓ | Stability ρ ↑ | ms/slide |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw ABMIL attention | 0.731 ± 0.247 | 0.823 ± 0.273 | 0.129 ± 0.172 | 0.397 ± 0.277 | 0.624 ± 0.256 | 0.910 | 0.668 ± 0.102 | 0.865 ± 0.102 | 0.414 | – | 3.2 |
| Emb-GradCAM | 0.327 ± 0.219 | 0.177 ± 0.163 | 0.212 ± 0.144 | 0.290 ± 0.113 | 0.216 ± 0.164 | 0.620 | 0.588 ± 0.129 | 0.876 ± 0.091 | 0.180 | – | 2.0 |
| Emb-GradCAM++ | 0.091 ± 0.141 | 0.103 ± 0.183 | 0.132 ± 0.151 | 0.255 ± 0.162 | 0.054 ± 0.089 | 0.110 | 0.190 ± 0.100 | 0.763 ± 0.143 | 0.105 | – | 2.2 |
| Integrated Gradients | 0.494 ± 0.226 | 0.214 ± 0.138 | 0.165 ± 0.113 | 0.307 ± 0.311 | 0.361 ± 0.230 | 0.900 | 0.426 ± 0.180 | 0.884 ± 0.089 | 0.153 | – | 13.2 |
| KernelSHAP | 0.330 ± 0.223 | 0.099 ± 0.103 | 0.166 ± 0.111 | 0.097 ± 0.036 | 0.228 ± 0.227 | 0.533 | 0.310 ± 0.185 | 0.894 ± 0.033 | 0.261 | – | 216.3 |
| TransMIL rollout | 0.754 ± 0.203 | 0.558 ± 0.226 | 0.125 ± 0.090 | 0.465 ± 0.287 | 0.640 ± 0.223 | 0.950 | 0.785 ± 0.256 | 0.936 ± 0.089 | 0.756 | – | 5.6 |
| MorphSal (ours) | 0.906 ± 0.168 | 0.879 ± 0.147 | 0.925 ± 0.208 | 0.907 ± 0.096 | 0.860 ± 0.210 | 0.980 | 0.907 ± 0.197 | 0.912 ± 0.176 | 0.546 | – | 3.0 |

## Table 4 – Witness-rate stratified

AUC: positives of the bin vs all negatives (seed ensemble).

| Witness bin (tumor fraction) | AUC (ABMIL) | AUC (MorphSal) | MorphAlign (GradCAM) | MorphAlign (MorphSal) |
|---|---|---|---|---|
| Bin 1: 1 patch – 1% | 0.875 | 0.959 | 0.160 | 0.800 |
| Bin 2: (1%, 5%] | 0.959 | 0.998 | 0.320 | 0.925 |
| Bin 3: (5%, 15%] | 0.993 | 1.000 | 0.361 | 0.930 |
| Bin 4: (15%, 40%] | 0.999 | 1.000 | 0.466 | 0.969 |

## Table 5 – Ablations

MorphSal-MIL; ablation rows use the ablation seeds; Full model uses all seeds.

| Variant | AUC | MorphAlign@R | BLR |
|---|---|---|---|
| Full model | 0.989 | 0.906 | 0.925 |
| −L_bc | 0.988 | 0.922 | 0.800 |
| −graph (no GAT) | 0.968 | 0.886 | 0.359 |

## Table 6 – Trust layer

Split conformal (LAC) at α = 0.1 calibrated on validation; OOD = pooled blur / JPEG-10 / pen marks / IHC-like / extreme stain sets (Mahalanobis on bag embeddings; energy on patches).

| Model | Coverage@α=0.1 | Avg set size | Deferral rate | OOD AUROC (Mahalanobis) | OOD AUROC (energy) | AUC drop under stain shift σ=0.05 |
|---|---|---|---|---|---|---|
| morphsal (vits_in) 1-seed ensemble, TS-calibrated | 0.610 | 0.620 | 0.380 | – | – | – |

## Table 7 – Biomarkers (research use only)

| Tumor-fraction MAE | Tumor-fraction r | TSR accuracy | TIL r |
|---|---|---|---|
| 0.0418 | 0.763 | 0.747 | 0.758 |

## Headline numbers

```
AUC_MORPHSAL = 0.9889
AUC_ABMIL_M1 = 0.9563
MORPHALIGN_MORPHSAL = 0.9059
MORPHALIGN_GRADCAM = 0.3270
BLR_REDUCTION_PCT = -335.8
AOPC_MORPHSAL = 0.9069
COVERAGE = 0.6100
DEFERRAL_RATE = 0.3800
OOD_AUROC = –
TISSUE_ACC_PHIKON = 0.9331
```

### Limitations

- NCT-CRC-HE-100K has documented dataset-specific biases (Ignatov & Malivenko, 2024); therefore only the external CRC-VAL-HE-7K set is used for testing.
- The 100K train/val split is patch-level (no patient IDs are available).
- MosaicWSI slides are synthetic arrangements of real patches, not real whole-slide images.

*Research use only – not for clinical diagnosis.*
