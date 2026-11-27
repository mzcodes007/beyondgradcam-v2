"""'demo_cases' stage: export inference artifacts and precompute ~24 curated test cases for
MorphSal Studio (DEMO_MODE serves only these, so the live demo works offline).

Cases are picked automatically from the external test mosaics: true positives across all four
witness bins, true negatives, false negatives (honest failures), a false positive if any, a
conformal "defer" case and an OOD case (pen-mark/stain-shift perturbed copy of a test slide).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger, timed
from core.provenance import DISCLAIMER, SMOKE_WATERMARK, dump_json, git_hash
from core.tissue import CLASSES
from data.datasets import stable_seed
from data.mosaic import load_jsonl
from data.render import overlay, tissue_rgb
from data.stain import Macenko, perturb
from features.store import available, feat_dir
from train.bags import load_bagset
from train.train_mil import RunSpec
from xai.case_pipeline import CasePipeline
from xai.context import compute_baseline, dev
from xai.prototypes import ProtoIndex

log = get_logger("demo")
OOD_PREF = ["ood_pen", "ood_stain", "ood_gray", "ood_blur", "ood_jpeg10"]


# ----------------------------------------------------------------------------- artifact export
def export_models(cfg, art: Path) -> None:
    _, prim = available(cfg)
    md = art / "models"
    md.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg.mil.seeds]
    ms, temps = [], []
    for s in seeds:
        d = RunSpec(prim, "morphsal", s).dir(cfg)
        if (d / "model.pt").exists():
            shutil.copy(d / "model.pt", md / f"morphsal_seed{s}.pt")
            ms.append(f"morphsal_seed{s}.pt")
            temps.append(json.loads((d / "calib.json").read_text())["T"])
    others = {}
    for m in ("abmil", "transmil"):
        d = RunSpec(prim, m, seeds[0]).dir(cfg)
        if (d / "model.pt").exists():
            shutil.copy(d / "model.pt", md / f"{m}_seed{seeds[0]}.pt")
            others[m] = f"{m}_seed{seeds[0]}.pt"
    fd = feat_dir(cfg, prim)
    shutil.copy(fd / "tissue_head.pt", md / "tissue_head.pt")
    base = compute_baseline(cfg, prim, "cpu")
    torch.save({"h": base.h.cpu(), "p": base.p.cpu()}, md / "baseline.pt")
    for f in ("conformal.json", "ood_stats.npz"):
        shutil.copy(resolve(cfg, "work") / "trust" / f, md / f)
    dump_json(md / "config.json", cfg)
    dump_json(md / "meta.json", {"backbone": prim, "morphsal": ms, "temps": temps, "others": others,
                                 "is_smoke": bool(cfg.is_smoke), "git_hash": git_hash(), "budget": cfg.budget})
    ref = pd.read_parquet(resolve(cfg, "work") / "index_nct100k.parquet")
    Image.open(ref[ref.cls == "NORM"].path.iloc[0]).convert("RGB").save(md / "macenko_reference.png")


def build_prototypes(cfg, art: Path) -> None:
    _, prim = available(cfg)
    work = resolve(cfg, "work")
    idx = pd.read_parquet(work / "index_nct100k.parquet")
    is_tr = np.load(work / "split_nct100k.npy")
    rng = np.random.default_rng(cfg.seed)
    pool = idx[is_tr == 1]
    n = min(int(cfg.demo.prototypes), len(pool))
    sel = pool.groupby("label", group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), max(1, n // 9)), random_state=cfg.seed))
    feats = np.asarray(np.load(feat_dir(cfg, prim) / "nct100k.npy", mmap_mode="r")[sel.patch_id.to_numpy()])
    tdir = art / "prototypes" / "thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    px = int(cfg.demo.proto_thumb)
    thumbs = []
    for k, (pid, path) in enumerate(zip(sel.patch_id, sel.path)):
        f = tdir / f"{k}.jpg"
        if not f.exists():
            Image.open(path).convert("RGB").resize((px, px), Image.BILINEAR).save(f, quality=85)
        thumbs.append(f"prototypes/thumbs/{k}.jpg")
    meta = pd.DataFrame({"patch_id": sel.patch_id.to_numpy(), "cls": sel.cls.to_numpy(), "thumb": thumbs})
    ProtoIndex(feats, meta).save(art / "prototypes")
    _ = rng
    log.info("prototype index: %d patches", len(meta))


# ----------------------------------------------------------------------------- selection
def select_cases(cfg, pipe: CasePipeline, test, prim: str) -> list[tuple[int, str, str | None]]:
    """Returns [(slide index, category, ood variant or None)]."""
    from trust import conformal as cf

    with torch.no_grad():
        probs = []
        for m, T in zip(pipe.morphsal, pipe.temps):
            ps = []
            for i in range(0, len(test), 64):
                idx = torch.arange(i, min(i + 64, len(test)), device=test.device)
                ps.append(torch.sigmoid(m(*test.batch(idx))["logit"] / T).cpu().numpy())
            probs.append(np.concatenate(ps))
    p = np.mean(probs, 0)
    dec = np.array([cf.decision(r) for r in cf.lac_sets(p, pipe.conformal["lac_qhat"])])
    y = test.y.cpu().numpy()
    bins = np.array([s["witness_bin"] for s in test.slides])
    n_total = int(cfg.demo.n_cases)
    per_bin = max(1, (n_total - 10) // 4)
    rng = np.random.default_rng(cfg.seed)
    picks: list[tuple[int, str, str | None]] = []
    used: set[int] = set()

    def take(cands, k, cat, ood=None):
        cands = [int(c) for c in cands if int(c) not in used]
        for c in cands[:k]:
            used.add(c)
            picks.append((c, cat, ood))

    for b in range(4):
        tp = np.flatnonzero((y == 1) & (dec == "cancer") & (bins == b))
        take(tp[np.argsort(-p[tp])], per_bin, "TP")
    fn = np.flatnonzero((y == 1) & (dec == "benign"))
    take(fn[np.argsort(bins[fn])], 2, "FN")
    take(np.flatnonzero(dec == "defer"), 1, "deferred")
    take(np.flatnonzero((y == 0) & (dec == "cancer")), 1, "FP")
    ood_v = next((v for v in OOD_PREF if (feat_dir(cfg, prim) / f"logits_val7k__{v}.npy").exists()), None)
    if ood_v:
        tp = np.flatnonzero((y == 1) & (bins >= 2))
        tp = [int(c) for c in tp if int(c) not in used]
        if tp:
            picks.append((tp[0], "OOD", ood_v))  # same slide may also appear clean
    tn = np.flatnonzero((y == 0) & (dec == "benign"))
    take(rng.permutation(tn), max(2, n_total - len(picks)), "TN")
    return picks[:max(n_total, len(picks))]


# ----------------------------------------------------------------------------- per case
def render_case(slide: dict, index: pd.DataFrame, out: Path, cell_px: int, variant: str | None, seed: int) -> Image.Image:
    G = slide["grid"]
    paths = index.set_index("patch_id").path
    ids = np.asarray(slide["patch_ids"])
    pdir = out / "patches"
    pdir.mkdir(parents=True, exist_ok=True)
    mosaic = Image.new("RGB", (G * cell_px, G * cell_px))
    for r in range(G):
        for c in range(G):
            pid = int(ids[r, c])
            img = Image.open(paths.loc[pid]).convert("RGB").resize((224, 224), Image.BILINEAR)
            if variant:
                img = perturb(img, variant, stable_seed(seed, variant, pid))
            img.save(pdir / f"{r}_{c}.jpg", quality=88)
            mosaic.paste(img.resize((cell_px, cell_px), Image.BILINEAR), (c * cell_px, r * cell_px))
    mosaic.save(out / "mosaic.jpg", quality=90)
    mosaic.resize((256, 256), Image.BILINEAR).save(out / "thumb.jpg", quality=85)
    return mosaic


def pixel_cams_for(ev: dict, out: Path, bb, head, macenko, k: int) -> dict:
    from data.render import colormap_rgba
    from xai.pixel_cam import pixel_cams

    res = {}
    pdir = out / "pixel"
    pdir.mkdir(exist_ok=True)
    for cell in ev["top_cells"][:k]:
        r, c = cell["r"], cell["c"]
        img = Image.open(out / "patches" / f"{r}_{c}.jpg").convert("RGB")
        if macenko is not None:
            img = macenko(img)
        cams = pixel_cams(bb, head, np.asarray(img))
        entry = {"target": CLASSES[int(cams.pop("_target"))], "probs": np.round(cams.pop("_probs"), 4).tolist(),
                 "methods": {}}
        for m, a in cams.items():
            f = pdir / f"{r}_{c}_{m}.png"
            Image.fromarray(colormap_rgba(a, "jet", 0.55)).save(f)
            entry["methods"][m] = f"pixel/{r}_{c}_{m}.png"
        res[f"{r}_{c}"] = entry
    return res


def run(cfg, force: bool = False) -> list[dict]:
    art = resolve(cfg, "artifacts")
    cases_dir = art / "demo_cases"
    if (cases_dir / "index.json").exists() and not force:
        log.info("demo cases exist, skipping")
        return []
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    device = dev()
    _, prim = available(cfg)
    with timed(log, "export models + prototypes"):
        export_models(cfg, art)
        build_prototypes(cfg, art)
    pipe = CasePipeline.from_artifacts(art, device)
    test = load_bagset(cfg, prim, "test", device)
    work = resolve(cfg, "work")
    index = pd.read_parquet(work / "index_val7k.parquet")
    picks = select_cases(cfg, pipe, test, prim)
    from models.backbones import load_backbone

    bb = load_backbone(prim, device)
    mac = Macenko(Image.open(art / "models" / "macenko_reference.png")) if cfg.stain.macenko else None
    summaries = []
    with timed(log, f"{len(picks)} demo cases"):
        for i, cat, variant in picks:
            s = test.slides[i]
            cid = s["id"] + (f"_{variant}" if variant else "")
            out = cases_dir / cid
            out.mkdir(parents=True, exist_ok=True)
            bs = load_bagset(cfg, prim, "test", device, variant=variant, slides=test.slides) if variant else test
            H, P = bs.batch(torch.tensor([i], device=device))
            lg = np.asarray(np.load(feat_dir(cfg, prim) / (f"logits_val7k__{variant}.npy" if variant else
                                                          "logits_val7k.npy"), mmap_mode="r")[np.asarray(s["patch_ids"]).ravel()])
            ev = pipe.evidence(H, P, lg, gt=s, with_shap=True)
            mosaic = render_case(s, index, out, int(cfg.demo.mosaic_cell_px), variant, cfg.seed)
            np.save(out / "embeddings.npy", H[0].cpu().numpy().astype(np.float16))
            (out / "maps").mkdir(exist_ok=True)
            for m, mp in ev["maps"].items():
                overlay(mosaic, np.array(mp)).resize((768, 768)).save(out / "maps" / f"{m}.png")
            Image.fromarray(tissue_rgb(np.array(s["tissue_map"]))).resize((768, 768), Image.NEAREST).save(
                out / "maps" / "gt.png")
            if bb is not None:
                head = pipe.head
                ev["pixel_cams"] = pixel_cams_for(ev, out, bb, head, mac, int(cfg.demo.pixel_cam_cells))
            tags = [cat]
            if ev["prediction"]["ood"]["flag"]:
                tags.append("OOD-flagged")
            if ev["prediction"]["decision"] == "defer":
                tags.append("Deferred")
            ev.update({"id": cid, "slide_id": s["id"], "category": cat, "tags": tags, "variant": variant,
                       "source": "CRC-VAL-HE-7K (external test)", "is_smoke": bool(cfg.is_smoke),
                       "watermark": SMOKE_WATERMARK if cfg.is_smoke else None, "disclaimer": DISCLAIMER,
                       "provenance": {"git_hash": git_hash(), "budget": cfg.budget, "backbone": prim}})
            dump_json(out / "evidence.json", ev)
            summaries.append({"id": cid, "category": cat, "tags": tags, "label": s["label"],
                              "prob": ev["prediction"]["prob"], "decision": ev["prediction"]["decision"],
                              "witness_bin": s["witness_bin"], "tumor_fraction": s["tumor_fraction"],
                              "ood": ev["prediction"]["ood"]["flag"], "variant": variant, "thumb": f"{cid}/thumb.jpg"})
            log.info("case %-24s %-8s p=%.3f %s", cid, cat, ev["prediction"]["prob"], ev["prediction"]["decision"])
    dump_json(cases_dir / "index.json", {"cases": summaries, "is_smoke": bool(cfg.is_smoke), "backbone": prim})
    rdir = art / "results"
    if rdir.exists():
        shutil.rmtree(rdir)
    shutil.copytree(resolve(cfg, "results"), rdir)
    return summaries


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
