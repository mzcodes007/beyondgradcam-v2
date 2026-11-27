"""Live inference for uploads and on-demand patch explanations.

Patch embedding uses ``artifacts/models/backbone.onnx`` via ONNX Runtime when present (works
offline), otherwise the torch backbone (downloaded / HF cache). Pixel-level CAMs need the torch
backbone. Everything reuses :class:`xai.case_pipeline.CasePipeline`, the same code that built
the precomputed demo cases.
"""
from __future__ import annotations

import io
import math
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from api import store
from api.settings import ARTIFACTS, MAX_UPLOAD_PATCHES
from core.log import get_logger
from core.provenance import DISCLAIMER, dump_json
from core.tissue import CLASSES
from data.render import colormap_rgba, overlay, tissue_rgb
from data.stain import Macenko
from trust.ood import energy_score

log = get_logger("api.inference")
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_lock = threading.Lock()


class Engine:
    """Lazily loaded models. ``available()`` tells the UI what live features exist."""

    def __init__(self) -> None:
        self._pipe = None
        self._onnx = None
        self._torch_bb = None
        self._torch_tried = False
        self._macenko = None
        self.error: str | None = None

    @property
    def pipe(self):
        if self._pipe is None:
            from xai.case_pipeline import CasePipeline

            self._pipe = CasePipeline.from_artifacts(ARTIFACTS, "cpu")
        return self._pipe

    def models_present(self) -> bool:
        return (ARTIFACTS / "models" / "meta.json").exists()

    def onnx_session(self):
        f = ARTIFACTS / "models" / "backbone.onnx"
        if self._onnx is None and f.exists():
            import onnxruntime as ort

            self._onnx = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        return self._onnx

    def torch_backbone(self):
        if not self._torch_tried:
            self._torch_tried = True
            from models.backbones import load_backbone

            self._torch_bb = load_backbone(store.meta().get("backbone", "phikon"), "cpu")
        return self._torch_bb

    def macenko(self):
        f = ARTIFACTS / "models" / "macenko_reference.png"
        if self._macenko is None:
            use = bool(self.pipe.cfg.stain.macenko) and f.exists()
            self._macenko = Macenko(Image.open(f)) if use else Macenko(None)
        return self._macenko

    def available(self) -> dict:
        if not self.models_present():
            return {"upload": False, "pixel_cam": False, "reason": "no model artifacts installed"}
        onnx_ok = (ARTIFACTS / "models" / "backbone.onnx").exists()
        return {"upload": True, "embedding": "onnx" if onnx_ok else "torch (downloads backbone on first use)",
                "pixel_cam": True, "reason": None}

    def embed(self, imgs: list[Image.Image]) -> torch.Tensor:
        mac = self.macenko()
        x = np.stack([np.asarray(mac(i.convert("RGB").resize((224, 224), Image.BILINEAR)), dtype=np.float32) / 255.0
                      for i in imgs]).transpose(0, 3, 1, 2)
        sess = self.onnx_session()
        if sess is not None:
            out = np.concatenate([sess.run(None, {"images": x[i:i + 16]})[0] for i in range(0, len(x), 16)])
            return torch.as_tensor(out, dtype=torch.float32)
        bb = self.torch_backbone()
        if bb is None:
            raise RuntimeError("No backbone available (no backbone.onnx and the torch backbone could not be loaded).")
        with torch.inference_mode():
            return torch.cat([bb(torch.as_tensor(x[i:i + 16])) for i in range(0, len(x), 16)]).float()


ENGINE = Engine()


# ----------------------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "queued"
    result: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)


JOBS: dict[str, Job] = {}


def read_images(files: list[tuple[str, bytes]]) -> list[tuple[str, Image.Image]]:
    out: list[tuple[str, Image.Image]] = []
    for name, data in files:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in sorted(z.namelist()):
                    if Path(n).suffix.lower() in IMG_EXT and not n.startswith("__MACOSX"):
                        out.append((Path(n).name, Image.open(io.BytesIO(z.read(n))).convert("RGB")))
        elif Path(name).suffix.lower() in IMG_EXT:
            out.append((name, Image.open(io.BytesIO(data)).convert("RGB")))
    if not out:
        raise ValueError("No images found (accepted: PNG, JPG, TIF, or a ZIP of them).")
    if len(out) > MAX_UPLOAD_PATCHES:
        raise ValueError(f"Too many patches ({len(out)}); the limit is {MAX_UPLOAD_PATCHES}.")
    return out


def start_job(files: list[tuple[str, bytes]]) -> Job:
    images = read_images(files)  # validate synchronously so the client gets a 400 immediately
    job = Job(id=uuid.uuid4().hex[:10])
    JOBS[job.id] = job
    threading.Thread(target=_run_job, args=(job, images), daemon=True).start()
    return job


def _step(job: Job, p: float, msg: str) -> None:
    job.progress, job.message, job.status = p, msg, "running"


def _run_job(job: Job, images: list[tuple[str, Image.Image]]) -> None:
    try:
        with _lock:
            _step(job, 0.05, "loading models")
            pipe = ENGINE.pipe
            _step(job, 0.15, f"embedding {len(images)} patch(es)")
            feats = ENGINE.embed([im for _, im in images])
            if len(images) == 1:
                job.result = _single_patch(job, images[0], feats)
            else:
                job.result = _mosaic(job, images, feats, pipe)
        job.status, job.progress, job.message = "done", 1.0, "done"
    except Exception as e:  # noqa: BLE001
        log.exception("job %s failed", job.id)
        job.status, job.error, job.message = "error", f"{type(e).__name__}: {e}", "failed"


def _single_patch(job: Job, item: tuple[str, Image.Image], feats: torch.Tensor) -> dict:
    name, img = item
    pipe = ENGINE.pipe
    with torch.no_grad():
        logits = pipe.head(feats).numpy()[0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    e = float(energy_score(logits[None])[0])
    thr = float(pipe.ood["energy_thr"])
    out_dir = store.uploads_dir() / f"patch_{job.id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    img.resize((224, 224)).save(out_dir / "patch.jpg", quality=90)
    cams = {}
    _step(job, 0.5, "pixel-level saliency")
    bb = ENGINE.torch_backbone()
    if bb is not None:
        from xai.pixel_cam import pixel_cams

        res = pixel_cams(bb, pipe.head, np.asarray(ENGINE.macenko()(img.resize((224, 224)))))
        res.pop("_target"), res.pop("_probs")
        for m, a in res.items():
            Image.fromarray(colormap_rgba(a, "jet", 0.55)).save(out_dir / f"{m}.png")
            cams[m] = f"/static/uploads/patch_{job.id}/{m}.png"
    protos = pipe.proto.neighbours(feats.numpy(), 6)[0] if pipe.proto is not None else []
    return {"kind": "patch", "name": name, "image": f"/static/uploads/patch_{job.id}/patch.jpg",
            "tissue_probs": {c: float(p) for c, p in zip(CLASSES, probs)},
            "tissue_pred": CLASSES[int(probs.argmax())], "energy": e, "energy_threshold": thr,
            "ood": e > thr, "pixel_cams": cams,
            "pixel_cam_note": None if cams else "Torch backbone unavailable offline; pixel CAMs need it.",
            "prototypes": protos, "disclaimer": DISCLAIMER}


def _mosaic(job: Job, images, feats: torch.Tensor, pipe) -> dict:
    n = len(images)
    G = max(2, math.ceil(math.sqrt(n)))
    N = G * G
    H = pipe.base.h.view(1, -1).repeat(N, 1).clone()
    H[:n] = feats
    pad = np.zeros(N, bool)
    pad[n:] = True
    with torch.no_grad():
        lg = pipe.head(H).numpy()
    P = torch.softmax(torch.as_tensor(lg), -1)
    P[n:] = pipe.base.p
    _step(job, 0.4, "running MorphSal-MIL + explanations")
    ev = pipe.evidence(H[None], P[None], lg, gt=None, with_shap=n <= 16)
    cid = f"upload_{job.id}"
    out = store.uploads_dir() / cid
    (out / "patches").mkdir(parents=True, exist_ok=True)
    (out / "maps").mkdir(exist_ok=True)
    _step(job, 0.8, "rendering")
    cell = 112
    mosaic = Image.new("RGB", (G * cell, G * cell), (40, 40, 48))
    for k, (_, im) in enumerate(images):
        r, c = divmod(k, G)
        im224 = im.resize((224, 224), Image.BILINEAR)
        im224.save(out / "patches" / f"{r}_{c}.jpg", quality=88)
        mosaic.paste(im224.resize((cell, cell)), (c * cell, r * cell))
    mosaic.save(out / "mosaic.jpg", quality=90)
    mosaic.resize((256, 256)).save(out / "thumb.jpg", quality=85)
    np.save(out / "embeddings.npy", H.numpy().astype(np.float16))
    for m, mp in ev["maps"].items():
        overlay(mosaic, np.array(mp)).resize((768, 768)).save(out / "maps" / f"{m}.png")
    Image.fromarray(tissue_rgb(np.array(ev["tissue_pred_map"]))).resize((768, 768), Image.NEAREST).save(
        out / "maps" / "tissue_pred.png")
    meta = store.meta()
    ev.update({"id": cid, "category": "upload", "tags": ["Upload"] + (["OOD-flagged"] if ev["prediction"]["ood"]["flag"] else [])
               + (["Deferred"] if ev["prediction"]["decision"] == "defer" else []),
               "source": f"user upload ({n} patches, grid {G}×{G}, {N - n} padding cells)",
               "pad_mask": pad.reshape(G, G).tolist(), "is_smoke": bool(meta.get("is_smoke")),
               "disclaimer": DISCLAIMER, "variant": None,
               "provenance": {"git_hash": meta.get("git_hash"), "budget": meta.get("budget"),
                              "backbone": meta.get("backbone")}})
    dump_json(out / "evidence.json", ev)
    return {"kind": "mosaic", "case_id": cid}


# ----------------------------------------------------------------------------- patch inspector
def explain_patch(case_id: str, r: int, c: int, method: str | None = None) -> dict:
    d = store.case_dir(case_id)
    ev = store.evidence(case_id)
    if d is None or ev is None:
        raise KeyError(case_id)
    G = ev["grid"]
    if not (0 <= r < G and 0 <= c < G):
        raise ValueError("cell out of range")
    i = r * G + c
    prefix = store.static_prefix(case_id)
    out: dict = {"case_id": case_id, "r": r, "c": c, "image": f"{prefix}/patches/{r}_{c}.jpg",
                 "tissue_probs": dict(zip(CLASSES, ev["tissue_probs"][i])),
                 "tissue_pred": CLASSES[int(np.argmax(ev["tissue_probs"][i]))],
                 "gt_tissue": CLASSES[ev["gt"]["tissue_map"][r][c]] if ev.get("gt") else None,
                 "saliency": {m: mp[r][c] for m, mp in ev["maps"].items()},
                 "padding": bool(ev.get("pad_mask", [[False] * G] * G)[r][c])}
    key = f"{r}_{c}"
    pc = (ev.get("pixel_cams") or {}).get(key)
    if pc is None and (d / "pixel" / f"{key}_gradcam.png").exists():
        pc = {"methods": {m: f"pixel/{key}_{m}.png" for m in ("gradcam", "gradcampp", "eigencam", "rollout")
                          if (d / "pixel" / f"{key}_{m}.png").exists()}}
    if pc is None and not out["padding"]:
        bb = ENGINE.torch_backbone() if ENGINE.models_present() else None
        if bb is not None:
            from xai.pixel_cam import pixel_cams

            with _lock:
                img = ENGINE.macenko()(Image.open(d / "patches" / f"{key}.jpg").convert("RGB"))
                res = pixel_cams(bb, ENGINE.pipe.head, np.asarray(img))
            res.pop("_target"), res.pop("_probs")
            (d / "pixel").mkdir(exist_ok=True)
            pc = {"methods": {}}
            for m, a in res.items():
                Image.fromarray(colormap_rgba(a, "jet", 0.55)).save(d / "pixel" / f"{key}_{m}.png")
                pc["methods"][m] = f"pixel/{key}_{m}.png"
            out["computed_live"] = True
    if pc:
        out["pixel_cams"] = {m: f"{prefix}/{p}" for m, p in pc["methods"].items() if method in (None, m)}
    else:
        out["pixel_cams"] = {}
        out["pixel_cam_note"] = "Pixel-level CAMs are precomputed for the most salient cells; others need the " \
                                "torch backbone, which is not available offline."
    emb = d / "embeddings.npy"
    if emb.exists() and ENGINE.models_present():
        try:
            proto = ENGINE.pipe.proto
            if proto is not None:
                out["prototypes"] = proto.neighbours(np.load(emb)[i:i + 1].astype(np.float32), 6)[0]
        except Exception as e:  # noqa: BLE001
            out["prototype_note"] = str(e)
    return out
