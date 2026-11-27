# Architecture

```
                         ┌──────────── Kaggle (GPU T4) ───────────────────────────────────────────┐
 NCT-CRC-HE-100K ──┐     │ discover → extract → tissue_head → mosaics → train → calibrate →       │
 CRC-VAL-HE-7K  ───┴──▶  │ xai → eval → figures → demo_cases → pack          (kaggle/run_all.py)  │
                         └───────────────────────────────┬────────────────────────────────────────┘
                                                         │ artifacts.zip  (+ results/)
                         ┌───────────────────────────────▼────────────────────────────────────────┐
                         │ artifacts/  models/ · demo_cases/ · prototypes/ · results/ · app.db    │
                         └───────┬───────────────────────────────────────────────┬────────────────┘
                                 │                                               │
                     FastAPI  (api/main.py, :8000)                   Next.js 14  (web/, :3000)
                     cases · patch explain · uploads/SSE             Library · Viewer (OpenSeadragon)
                     benchmarks · feedback · arena · PDF  ◀──/api──  Benchmarks · Arena · Feedback
```

## Pipeline modules
| Stage | Module | Output |
|---|---|---|
| discover | `data/discover.py` | `work/index_{nct100k,val7k}.parquet` |
| extract | `features/extract.py` | `work/features/{backbone}/{split}.npy` (float16), perturbed `val7k__*.npy` |
| tissue_head | `train/train_tissue.py` | `tissue_head.pt`, `logits_*.npy`, `results/tissue_head.json` |
| mosaics | `data/mosaic.py` | `work/mosaics/{train,val,test}.jsonl` |
| train | `train/train_mil.py` | `work/runs/{bb}/{model}[__abl]/seed{s}/{model.pt,preds.npz,result.json}` |
| calibrate | `trust/fit.py` | `calib.json` per run, `work/trust/{conformal.json,ood_stats.npz}` |
| xai | `xai/run_xai.py` | `results/xai_metrics.json`, `work/xai/maps.npz` |
| eval | `eval/run_eval.py` | `results/{cls_metrics,trust,biomarkers,ablations,headline}.json` |
| figures | `eval/make_report_tables.py` + `eval/figures.py` | `results/RESULTS_FOR_REPORT.md`, `results/figures/fig1–10.{png,svg}` |
| demo_cases | `scripts/build_demo_cases.py` | `artifacts/{models,prototypes,demo_cases,results}` |
| pack | `scripts/pack_artifacts.py` | `artifacts.zip` (+ ONNX backbone/head) |

Every results JSON is written by `core.provenance.write_results`, which stamps the seed, full config, git hash, package versions and the SMOKE flag.

## MorphSal-MIL
```
H (N×D frozen embeddings) ──proj──▶ h ──GAT×2 (JS-gated, 8-neighbour grid)──▶ z
P (N×9 tissue-head probs) ──────────────┘ gate g_ij = exp(−JS(p_i,p_j)/τ)
logit_i = wᵀ(tanh(Vz_i) ⊙ σ(Uz_i)) + β·W_p p_i  →  a = softmax(logit)
Z = Σ a_i z_i  →  c = σ(CZ) (9 concepts), r = RZ (16)  →  y = h([c; r]),  frac = σ(FZ)
MorphSal map = a ⊙ S_g(a)   (S_g: diffusion along gated edges, i.e. boundary-aware smoothing)
```
Boundary-Consistency loss: `L_bc = mean_S (ã_i − ã_j)² + mean_B max(0, m − |ã_i − ã_j|)`. Here S is the set of same-region edges and B the set of edges whose endpoints differ in exactly one being tumor; regions are the argmax of the detached tissue head.

## One evidence builder
`xai/case_pipeline.py::CasePipeline.evidence()` turns any bag into the full evidence bundle: prediction, conformal set, OOD, all maps, concepts, biomarkers, counterfactual, prototypes, per-slide metrics and narrative. The demo builder (offline, on Kaggle) and the API's live upload analysis both call it, so precomputed and live cases are identical in form.

## Demo safety
`DEMO_MODE=1` (default) serves only the precomputed `artifacts/demo_cases`, so the live presentation works offline. Uploads still work when model artifacts are present. Patch embedding uses ONNX Runtime (`backbone.onnx`), so no network is needed. Pixel CAMs use the torch backbone: they are precomputed for the most salient cells and computed live elsewhere when the backbone is available.
