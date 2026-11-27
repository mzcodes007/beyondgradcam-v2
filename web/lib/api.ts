// Typed client for the MorphSal Studio API (proxied at /api by next.config.mjs).

export type Grid = number[][];

export interface CaseSummary {
  id: string;
  category: string;
  tags: string[];
  label: number | null;
  prob: number;
  decision: "cancer" | "benign" | "defer";
  witness_bin: number | null;
  tumor_fraction: number | null;
  ood: boolean;
  variant: string | null;
  thumb_url: string;
  origin: "demo" | "upload";
}

export interface Prototype {
  proto: number;
  cls: string;
  similarity: number;
  thumb: string;
}

export interface ConceptItem {
  concept: string;
  name: string;
  activation: number;
  weight: number;
  contribution: number;
}

export interface Evidence {
  id: string;
  grid: number;
  category: string;
  tags: string[];
  source: string;
  variant: string | null;
  is_smoke: boolean;
  disclaimer: string;
  static_prefix: string;
  prediction: {
    prob: number;
    prob_std: number;
    per_seed: number[];
    decision: "cancer" | "benign" | "defer";
    conformal_set: string[];
    conformal: { method: string; alpha: number; qhat: number };
    ood: { flag: boolean; mahalanobis: number; mahalanobis_threshold: number; energy_outlier_fraction: number; reason: string | null };
    temperature: number;
    model: string;
  };
  maps: Record<string, Grid>;
  tissue_pred_map: Grid;
  tissue_probs: number[][];
  concepts: { available: boolean; bias?: number; residual?: number; logit?: number; concepts?: ConceptItem[] };
  biomarkers: {
    tumor_fraction_pred: number | null;
    tumor_fraction_map: number | null;
    tsr_pred: number | null;
    tsr_high_pred: boolean | null;
    til_pred: number | null;
  };
  counterfactual: {
    applicable: boolean;
    found?: boolean;
    size?: number;
    cells_rc?: [number, number][];
    p_original?: number;
    p_flipped?: number;
    reason?: string;
    max_removed?: number;
    p_after_max?: number;
  };
  top_cells: { r: number; c: number; score: number; tissue_pred: string; tissue_conf: number; prototypes: Prototype[] }[];
  gt?: {
    label: number;
    tumor_fraction: number;
    tsr: number | null;
    tsr_high: boolean | null;
    til_score: number | null;
    witness_bin: number;
    tissue_map: Grid;
  };
  slide_metrics?: Record<string, Record<string, number | null>>;
  narrative: { mode: string; summary: string; sentences: string[]; text: string; disclaimer: string; model?: string };
  pad_mask?: boolean[][];
  provenance?: Record<string, string>;
}

export interface Health {
  status: string;
  demo_mode: boolean;
  n_cases: number;
  is_smoke: boolean;
  watermark: string | null;
  backbone: string | null;
  budget: string | null;
  git_hash: string | null;
  live: { upload: boolean; pixel_cam: boolean; embedding?: string; reason: string | null };
  disclaimer: string;
}

export interface Meta {
  classes: string[];
  names: Record<string, string>;
  teaching: Record<string, string>;
  colors: Record<string, string>;
  methods: Record<string, string>;
  biomarkers: Record<string, string>;
  disclaimer: string;
}

export interface PatchExplain {
  case_id: string;
  r: number;
  c: number;
  image: string;
  tissue_probs: Record<string, number>;
  tissue_pred: string;
  gt_tissue: string | null;
  saliency: Record<string, number>;
  padding: boolean;
  pixel_cams: Record<string, string>;
  pixel_cam_note?: string;
  prototypes?: Prototype[];
  computed_live?: boolean;
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, { cache: "no-store", ...init });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const fmtPct = (x: number | null | undefined, d = 0) => (x == null || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(d)}%`);
export const fmt = (x: number | null | undefined, d = 3) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d));

export const DECISION_LABEL: Record<string, string> = {
  cancer: "Cancer",
  benign: "Benign",
  defer: "Uncertain – defer to pathologist",
};

export const METHOD_ORDER = ["morphsal", "attention", "emb_gradcam", "emb_gradcampp", "ig", "kernelshap", "rollout", "morphsal_attention"];
export const METHOD_SHORT: Record<string, string> = {
  morphsal: "MorphSal",
  morphsal_attention: "MorphSal attn",
  attention: "ABMIL attn",
  emb_gradcam: "GradCAM",
  emb_gradcampp: "GradCAM++",
  ig: "Int. Grad.",
  kernelshap: "KernelSHAP",
  rollout: "TransMIL rollout",
};
export const BIN_LABEL = ["1 patch – 1%", "1 – 5%", "5 – 15%", "15 – 40%"];
