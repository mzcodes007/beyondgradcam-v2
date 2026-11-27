"""Shared MIL training loop (ABMIL, TransMIL, CLAM-SB, MorphSal-MIL + ablations), multi-seed.

Batching note: the spec's "batch = 1 slide, gradient accumulation 8" is implemented as a batch of
8 equal-size bags with the loss averaged; with no batch-dependent layers (no BatchNorm) the
gradient is identical, and it is ~8× faster.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger
from core.provenance import read_results, seed_everything, write_results
from features.store import available, baseline_backbone, feat_dir
from models.losses import total_loss
from models.mil import build_model, n_params
from train.bags import BagSet, load_bagset

log = get_logger("train_mil")


def dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class RunSpec:
    backbone: str
    model: str
    seed: int
    ablation: str | None = None

    @property
    def feat_key(self) -> str:
        return f"{self.backbone}_nomacenko" if self.ablation == "no_macenko" else self.backbone

    @property
    def name(self) -> str:
        return self.model + (f"__{self.ablation}" if self.ablation else "")

    def dir(self, cfg) -> Path:
        return resolve(cfg, "work") / "runs" / self.backbone / self.name / f"seed{self.seed}"


def jobs(cfg) -> list[RunSpec]:
    """All training runs required by Tables 2, 4, 5 for this budget."""
    bbs, prim = available(cfg)
    base = baseline_backbone(cfg)
    out: list[RunSpec] = []
    for s in cfg.mil.seeds:
        out += [RunSpec(prim, m, s) for m in cfg.mil.models]
        if base != prim:
            out += [RunSpec(base, m, s) for m in ["abmil", *cfg.mil.extra_on_baseline]]
    if cfg.ablations.enabled:
        for v in cfg.ablations.variants:
            for s in cfg.ablations.seeds:
                if v == "vits_in":
                    if base != prim and "morphsal" not in cfg.mil.extra_on_baseline:
                        out.append(RunSpec(base, "morphsal", s))
                elif v == "no_macenko":
                    if (feat_dir(cfg, f"{prim}_nomacenko") / "logits_nct100k.npy").exists():
                        out.append(RunSpec(prim, "morphsal", s, "no_macenko"))
                else:
                    out.append(RunSpec(prim, "morphsal", s, v))
    seen, uniq = set(), []
    for j in out:
        if j not in seen:
            seen.add(j)
            uniq.append(j)
    return uniq


def loss_weights(cfg, ablation: str | None) -> dict:
    lc = cfg.loss
    return {"bc": 0.0 if ablation == "no_bc" else lc.lambda_bc, "tv": lc.lambda_tv, "cpt": lc.lambda_cpt,
            "frac": lc.lambda_frac, "inst": lc.lambda_inst, "margin": lc.bc_margin}


@torch.no_grad()
def predict(model: torch.nn.Module, bs: BagSet, batch: int = 64, keep_attn: bool = True) -> dict[str, np.ndarray]:
    model.eval()
    keys = ["logit", "Z", "attn", "frac", "concepts"]
    acc: dict[str, list] = {k: [] for k in keys}
    for i in range(0, len(bs), batch):
        idx = torch.arange(i, min(i + batch, len(bs)), device=bs.device)
        out = model(*bs.batch(idx))
        for k in keys:
            if out.get(k) is not None and (k != "attn" or keep_attn):
                acc[k].append(out[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items() if v}


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def train_one(cfg, spec: RunSpec, data: dict[str, BagSet], force: bool = False) -> Path:
    out_dir = spec.dir(cfg)
    if (out_dir / "result.json").exists() and not force:
        return out_dir
    seed_everything(spec.seed)
    tr, va = data["train"], data["val"]
    D = tr.feats.shape[1]
    model = build_model(spec.model, D, cfg, spec.ablation).to(tr.device)
    mc = cfg.mil
    opt = torch.optim.AdamW(model.parameters(), lr=mc.lr, weight_decay=mc.wd)
    spe = int(np.ceil(len(tr) / mc.accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spe * mc.epochs)
    lam = loss_weights(cfg, spec.ablation)
    g = torch.Generator().manual_seed(spec.seed)
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(mc.epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g).to(tr.device)
        tot = 0.0
        for i in range(0, len(perm), mc.accum):
            idx = perm[i:i + mc.accum]
            H, P = tr.batch(idx)
            out = model(H, P)
            loss, parts = total_loss(model, out, tr.y[idx], P, tr.comp[idx], tr.frac[idx], lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        pv = predict(model, va, mc.eval_batch, keep_attn=False)
        auc = safe_auc(va.y.cpu().numpy(), pv["logit"])
        hist.append({"epoch": ep, "loss": tot / spe, "val_auc": auc})
        score = auc if not np.isnan(auc) else -tot
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= mc.patience:
                break
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "spec": spec.__dict__, "in_dim": D}, out_dir / "model.pt")
    preds = {}
    for split in ("val", "test"):
        p = predict(model, data[split], mc.eval_batch)
        preds.update({f"{split}_{k}": v for k, v in p.items()})
    preds["train_Z"] = predict(model, tr, mc.eval_batch, keep_attn=False)["Z"]
    np.savez_compressed(out_dir / "preds.npz", **preds)
    secs = time.time() - t0
    write_results(out_dir / "result.json", {"spec": spec.__dict__, "best_val_auc": best, "epochs": len(hist),
                                            "seconds": secs, "n_params": n_params(model), "history": hist}, cfg)
    log.info("%-34s seed %d | val AUC %.4f | %d ep | %.0fs", f"{spec.backbone}/{spec.name}", spec.seed, best,
             len(hist), secs)
    return out_dir


def load_model(cfg, spec: RunSpec, device: str = "cpu") -> torch.nn.Module:
    ck = torch.load(spec.dir(cfg) / "model.pt", map_location=device, weights_only=False)
    m = build_model(spec.model, ck["in_dim"], cfg, spec.ablation)
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device)


def run(cfg, force: bool = False) -> list[RunSpec]:
    js = jobs(cfg)
    log.info("%d training runs", len(js))
    cache: dict[str, dict[str, BagSet]] = {}
    for spec in js:
        if (spec.dir(cfg) / "result.json").exists() and not force:
            continue
        if spec.feat_key not in cache:
            cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cache[spec.feat_key] = {s: load_bagset(cfg, spec.feat_key, s, dev()) for s in ("train", "val", "test")}
        train_one(cfg, spec, cache[spec.feat_key], force)
    summary = {f"{j.backbone}/{j.name}/seed{j.seed}": read_results(j.dir(cfg) / "result.json")["best_val_auc"]
               for j in js if (j.dir(cfg) / "result.json").exists()}
    write_results(resolve(cfg, "results") / "training_summary.json", {"runs": summary}, cfg)
    return js


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
