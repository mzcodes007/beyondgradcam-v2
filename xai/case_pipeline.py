"""One slide → complete evidence bundle (prediction, trust, maps, concepts, biomarkers, prototypes,
counterfactual, narrative). Used by the demo-case builder (Kaggle) and by the API for uploads, so
precomputed and live cases are produced by identical code."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from core.config import Cfg, _wrap
from core.tissue import CLASSES
from eval.metrics_xai import all_localization
from models.mil import build_model
from models.tissue_head import TissueHead
from trust import conformal as cf
from trust.ood import energy_score, mahalanobis_score
from biomarkers.compute import predicted as bm_predicted
from xai.concepts import concept_waterfall
from xai.counterfactual import minimal_evidence_set
from xai.narrative import template_report
from xai.prototypes import ProtoIndex
from xai.slide_methods import METHOD_MODEL, Baseline, explain

MAP_METHODS = ["morphsal", "attention", "emb_gradcam", "emb_gradcampp", "ig", "kernelshap", "rollout"]


def _mm(s: np.ndarray) -> np.ndarray:
    s = np.nan_to_num(np.asarray(s, dtype=np.float64))
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else np.zeros_like(s)


class CasePipeline:
    def __init__(self, cfg: Cfg, device: str, morphsal: list[torch.nn.Module], temps: list[float],
                 others: dict[str, torch.nn.Module], base: Baseline, conformal: dict, ood: dict,
                 head: TissueHead, proto: ProtoIndex | None, backbone_key: str):
        self.cfg, self.device = cfg, device
        self.morphsal, self.temps, self.others = morphsal, temps, others
        self.base, self.conformal, self.ood, self.head, self.proto = base, conformal, ood, head, proto
        self.backbone_key = backbone_key

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _load_model(path: Path, cfg, device) -> torch.nn.Module:
        ck = torch.load(path, map_location=device, weights_only=False)
        sp = ck["spec"]
        m = build_model(sp["model"], ck["in_dim"], cfg, sp.get("ablation"))
        m.load_state_dict(ck["state_dict"])
        return m.eval().to(device)

    @classmethod
    def from_artifacts(cls, art: Path, device: str = "cpu") -> "CasePipeline":
        md = art / "models"
        cfg = _wrap(json.loads((md / "config.json").read_text()))
        meta = json.loads((md / "meta.json").read_text())
        ms = [cls._load_model(md / f, cfg, device) for f in meta["morphsal"]]
        others = {k: cls._load_model(md / f, cfg, device) for k, f in meta["others"].items()}
        b = torch.load(md / "baseline.pt", map_location=device)
        ck = torch.load(md / "tissue_head.pt", map_location=device, weights_only=False)
        head = TissueHead(ck["config"]["in_dim"], 9, ck["config"]["kind"], ck["config"]["hidden"])
        head.load_state_dict(ck["state_dict"])
        ood = dict(np.load(md / "ood_stats.npz"))
        proto = ProtoIndex.load(art / "prototypes") if (art / "prototypes" / "proto_meta.parquet").exists() else None
        return cls(cfg, device, ms, meta["temps"], others, Baseline(b["h"], b["p"]),
                   json.loads((md / "conformal.json").read_text()), ood, head.eval().to(device), proto,
                   meta["backbone"])

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def tissue_logits(self, H: torch.Tensor) -> np.ndarray:
        return self.head(H[0]).cpu().numpy()

    def evidence(self, H: torch.Tensor, P: torch.Tensor, tissue_logits: np.ndarray, gt: dict | None = None,
                 with_shap: bool = True) -> dict:
        """``H[1,N,D]``, ``P[1,N,9]``; ``gt`` = mosaic record (optional)."""
        G = int(round(H.shape[1] ** 0.5))
        cfg = self.cfg
        with torch.no_grad():
            outs = [m(H, P) for m in self.morphsal]
        probs = [float(torch.sigmoid(o["logit"][0] / T)) for o, T in zip(outs, self.temps)]
        p, p_std = float(np.mean(probs)), float(np.std(probs))
        o0, m0 = outs[0], self.morphsal[0]
        sets = cf.lac_sets(np.array([p]), self.conformal["lac_qhat"])[0]
        decision = cf.decision(sets)
        # OOD
        maha = float(mahalanobis_score(o0["Z"].cpu().numpy(), {"mus": self.ood["mus"], "prec": self.ood["prec"]})[0])
        energies = energy_score(tissue_logits)
        e_frac = float((energies > float(self.ood["energy_thr"])).mean())
        flag_m = maha > float(self.ood["maha_thr"])
        flag_e = e_frac > 0.3
        reasons = []
        if flag_m:
            reasons.append("slide embedding far from training distribution")
        if flag_e:
            reasons.append(f"{e_frac:.0%} of patches look unlike any training tissue")
        ood = {"flag": bool(flag_m or flag_e), "mahalanobis": maha, "mahalanobis_threshold": float(self.ood["maha_thr"]),
               "energy_outlier_fraction": e_frac, "reason": "; ".join(reasons) or None}
        # maps
        maps: dict[str, list] = {}
        models = {"morphsal": m0, **self.others}
        for meth in MAP_METHODS:
            if meth == "kernelshap" and not with_shap:
                continue
            if METHOD_MODEL[meth] not in models:
                continue
            s = explain(meth, models[METHOD_MODEL[meth]], H, P, self.base, cfg)
            maps[meth] = np.round(_mm(s).reshape(G, G), 4).tolist()
        maps["morphsal_attention"] = np.round(_mm(o0["attn"][0].cpu().numpy()).reshape(G, G), 4).tolist()
        tprobs = torch.softmax(torch.as_tensor(tissue_logits), -1).numpy()
        pred_map = tprobs.argmax(1).reshape(G, G)
        ms_map = np.array(maps["morphsal"]).ravel()
        # concepts, biomarkers, counterfactual
        concepts = concept_waterfall(m0, H, P)
        frac = float(o0["frac"][0]) if o0.get("frac") is not None else None
        bm = bm_predicted(tprobs, G, frac, cfg.mosaic.tsr_radius)
        bm.pop("pred_map")
        cfx = minimal_evidence_set(m0, H, P, ms_map, self.base, self.temps[0])
        if cfx.get("cells"):
            cfx["cells_rc"] = [[int(i // G), int(i % G)] for i in cfx["cells"]]
        # top cells + prototypes
        top = np.argsort(-ms_map, kind="stable")[:8]
        protos = self.proto.neighbours(H[0, top].cpu().numpy(), 6) if self.proto is not None else [[] for _ in top]
        top_cells = [{"r": int(i // G), "c": int(i % G), "score": float(ms_map[i]),
                      "tissue_pred": CLASSES[int(tprobs[i].argmax())], "tissue_conf": float(tprobs[i].max()),
                      "prototypes": protos[k]} for k, i in enumerate(top)]
        ev = {
            "grid": G,
            "prediction": {"prob": p, "prob_std": p_std, "per_seed": probs, "decision": decision,
                           "conformal_set": [cf.LABELS[k] for k in range(2) if sets[k]],
                           "conformal": {"method": "LAC", "alpha": self.conformal["alpha"],
                                         "qhat": self.conformal["lac_qhat"]}, "ood": ood,
                           "temperature": self.temps[0], "model": f"MorphSal-MIL ({self.backbone_key}), "
                                                                  f"{len(self.morphsal)}-seed ensemble"},
            "maps": maps,
            "tissue_pred_map": pred_map.tolist(),
            "tissue_probs": np.round(tprobs, 3).tolist(),
            "concepts": concepts,
            "biomarkers": bm,
            "counterfactual": cfx,
            "top_cells": top_cells,
            "explained_models": {m: METHOD_MODEL[m] for m in maps if m in METHOD_MODEL},
        }
        if gt is not None:
            tmap = np.asarray(gt["tissue_map"])
            ev["gt"] = {k: gt.get(k) for k in ["label", "tumor_fraction", "tsr", "tsr_high", "til_score", "witness_bin"]}
            ev["gt"]["tissue_map"] = gt["tissue_map"]
            if gt["label"]:
                ev["slide_metrics"] = {m: {k: (None if v != v else round(float(v), 4))
                                           for k, v in all_localization(np.array(s), tmap).items()}
                                       for m, s in maps.items() if m != "morphsal_attention"}
        ev["narrative"] = template_report(ev)
        return ev
