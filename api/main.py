"""MorphSal Studio API (FastAPI). Run: ``uvicorn api.main:app --port 8000``.

DEMO_MODE=1 (default) serves the precomputed cases in artifacts/demo_cases, so a live demo cannot
fail offline; upload analysis is still offered when model artifacts are present.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import random
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlmodel import select

from api import store
from api.db import ArenaVote, Feedback, session
from api.inference import ENGINE, JOBS, explain_patch, start_job
from api.pdf import build_pdf
from api.settings import ARTIFACTS, CORS_ORIGINS, DEMO_MODE, DOCS_DIR
from biomarkers.compute import EXPLAIN as BIOMARKER_EXPLAIN
from core.provenance import DISCLAIMER, SMOKE_WATERMARK
from core.tissue import CLASSES, NAMES, TEACHING
from data.render import TISSUE_COLORS
from eval.arena import arena_stats
from eval.plotstyle import METHOD_LABELS

app = FastAPI(title="MorphSal Studio API", version="2.0.0",
              description=f"BeyondGradCAM 2.0 — morphology-aligned explainable MIL. {DISCLAIMER}")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS + ["*"], allow_methods=["*"], allow_headers=["*"])

for name, sub in (("cases", "demo_cases"), ("uploads", "uploads"), ("prototypes", "prototypes"),
                  ("results", "results")):
    d = ARTIFACTS / sub
    d.mkdir(parents=True, exist_ok=True)
    app.mount(f"/static/{name}", StaticFiles(directory=d), name=name)

@app.on_event("startup")
def _init_db() -> None:
    from api.db import engine

    engine()


ARENA_METHODS = ["morphsal", "attention", "emb_gradcam", "emb_gradcampp", "ig", "kernelshap", "rollout"]
_ARENA_PAIRS: dict[str, dict] = {}


# ----------------------------------------------------------------------------- meta
@app.get("/health")
def health() -> dict:
    idx = store.index()
    meta = store.meta()
    return {"status": "ok", "demo_mode": DEMO_MODE, "n_cases": len(idx["cases"]),
            "is_smoke": bool(idx.get("is_smoke") or meta.get("is_smoke")),
            "watermark": SMOKE_WATERMARK if (idx.get("is_smoke") or meta.get("is_smoke")) else None,
            "backbone": meta.get("backbone"), "budget": meta.get("budget"), "git_hash": meta.get("git_hash"),
            "live": ENGINE.available(), "disclaimer": DISCLAIMER}


@app.get("/meta")
def meta() -> dict:
    return {"classes": CLASSES, "names": NAMES, "teaching": TEACHING, "colors": TISSUE_COLORS,
            "methods": METHOD_LABELS, "biomarkers": BIOMARKER_EXPLAIN, "disclaimer": DISCLAIMER}


# ----------------------------------------------------------------------------- cases
def _summary_from_ev(ev: dict) -> dict:
    return {"id": ev["id"], "category": ev.get("category"), "tags": ev.get("tags", []),
            "label": (ev.get("gt") or {}).get("label"), "prob": ev["prediction"]["prob"],
            "decision": ev["prediction"]["decision"], "witness_bin": (ev.get("gt") or {}).get("witness_bin"),
            "tumor_fraction": (ev.get("gt") or {}).get("tumor_fraction"), "ood": ev["prediction"]["ood"]["flag"],
            "variant": ev.get("variant"), "thumb": f"{ev['id']}/thumb.jpg"}


@app.get("/cases")
def cases(include_uploads: bool = True) -> dict:
    idx = store.index()
    items = [dict(c, origin="demo", thumb_url=f"/static/cases/{c['thumb']}") for c in idx["cases"]]
    if include_uploads:
        for d in sorted(store.uploads_dir().glob("upload_*"), key=lambda p: -p.stat().st_mtime):
            ev = store.evidence(d.name)
            if ev:
                s = _summary_from_ev(ev)
                items.append(dict(s, origin="upload", thumb_url=f"/static/uploads/{s['thumb']}"))
    return {"cases": items, "is_smoke": idx.get("is_smoke", False), "backbone": idx.get("backbone")}


@app.get("/cases/{case_id}")
def case(case_id: str) -> dict:
    ev = store.evidence(case_id)
    if ev is None:
        raise HTTPException(404, f"case {case_id} not found")
    return dict(ev, static_prefix=store.static_prefix(case_id))


@app.get("/cases/{case_id}/narrative")
def narrative(case_id: str, mode: Literal["template", "llm"] = "template") -> dict:
    from xai.narrative import report

    ev = store.evidence(case_id)
    if ev is None:
        raise HTTPException(404, "case not found")
    return report(ev, mode)


@app.get("/patch/{case_id}/{r}/{c}/explain")
def patch_explain(case_id: str, r: int, c: int, method: str | None = None) -> dict:
    try:
        return explain_patch(case_id, r, c, method)
    except KeyError:
        raise HTTPException(404, "case not found") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/report/{case_id}.pdf")
def report_pdf(case_id: str) -> Response:
    ev = store.evidence(case_id)
    d = store.case_dir(case_id)
    if ev is None or d is None:
        raise HTTPException(404, "case not found")
    pdf = build_pdf(ev, d)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="morphsal_{case_id}.pdf"'})


# ----------------------------------------------------------------------------- uploads
@app.post("/analyze")
async def analyze(files: list[UploadFile] = File(...)) -> dict:
    if not ENGINE.available()["upload"]:
        raise HTTPException(503, "Upload analysis needs model artifacts (artifacts/models).")
    payload = [(f.filename or "upload", await f.read()) for f in files]
    try:
        job = start_job(payload)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"job_id": job.id}


@app.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    j = JOBS.get(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return {"id": j.id, "status": j.status, "progress": j.progress, "message": j.message, "result": j.result,
            "error": j.error}


@app.get("/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    if job_id not in JOBS:
        raise HTTPException(404, "job not found")

    async def gen():
        last = None
        while True:
            j = JOBS[job_id]
            state = (j.status, round(j.progress, 3), j.message)
            if state != last:
                yield f"data: {json.dumps(job(job_id))}\n\n"
                last = state
            if j.status in ("done", "error"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ----------------------------------------------------------------------------- benchmarks
@app.get("/benchmarks")
def benchmarks() -> dict:
    r = store.results()
    r["figure_urls"] = {f: f"/static/results/figures/{f}" for f in r["figures"]}
    return r


# ----------------------------------------------------------------------------- feedback
class FeedbackIn(BaseModel):
    case_id: str
    r: int = Field(ge=0, le=63)
    c: int = Field(ge=0, le=63)
    kind: Literal["correct", "wrong", "missed"]
    note: str | None = Field(default=None, max_length=500)


@app.post("/feedback")
def post_feedback(fb: FeedbackIn) -> dict:
    if store.evidence(fb.case_id) is None:
        raise HTTPException(404, "case not found")
    with session() as s:
        row = Feedback(**fb.model_dump())
        s.add(row)
        s.commit()
        s.refresh(row)
        return {"id": row.id}


@app.get("/feedback")
def list_feedback(case_id: str | None = None) -> dict:
    with session() as s:
        q = select(Feedback)
        if case_id:
            q = q.where(Feedback.case_id == case_id)
        rows = s.exec(q).all()
    return {"items": [r.model_dump(mode="json") for r in rows]}


@app.delete("/feedback/{fid}")
def delete_feedback(fid: int) -> dict:
    with session() as s:
        row = s.get(Feedback, fid)
        if row is None:
            raise HTTPException(404, "not found")
        s.delete(row)
        s.commit()
    return {"deleted": fid}


@app.get("/feedback.csv")
def feedback_csv() -> PlainTextResponse:
    with session() as s:
        rows = s.exec(select(Feedback)).all()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "case_id", "r", "c", "kind", "note", "created"])
    for r in rows:
        w.writerow([r.id, r.case_id, r.r, r.c, r.kind, r.note or "", r.created.isoformat()])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="morphsal_feedback.csv"'})


@app.get("/active-learning")
def active_learning() -> dict:
    """Queue ranked by pathologist disputes (wrong/missed marks) + model uncertainty + deferral."""
    with session() as s:
        rows = s.exec(select(Feedback)).all()
    disputes: dict[str, int] = {}
    agree: dict[str, int] = {}
    for r in rows:
        if r.kind in ("wrong", "missed"):
            disputes[r.case_id] = disputes.get(r.case_id, 0) + 1
        else:
            agree[r.case_id] = agree.get(r.case_id, 0) + 1
    out = []
    for c in cases()["cases"]:
        unc = 1 - abs(c["prob"] - 0.5) * 2
        score = disputes.get(c["id"], 0) + unc + (0.5 if c["decision"] == "defer" else 0) + (0.5 if c["ood"] else 0)
        out.append({**c, "disputes": disputes.get(c["id"], 0), "agreements": agree.get(c["id"], 0),
                    "uncertainty": unc, "priority": score})
    out.sort(key=lambda d: -d["priority"])
    return {"queue": out}


# ----------------------------------------------------------------------------- arena
@app.get("/arena")
def arena_pair() -> dict:
    """A random cancer case and two anonymised saliency maps (random methods, random sides)."""
    pool = [c for c in store.index()["cases"] if c.get("label") == 1]
    if not pool:
        raise HTTPException(404, "no cases available")
    c = random.choice(pool)
    ev = store.evidence(c["id"])
    methods = [m for m in ARENA_METHODS if m in ev["maps"]]
    a, b = random.sample(methods, 2)
    pid = secrets.token_urlsafe(8)
    _ARENA_PAIRS[pid] = {"case_id": c["id"], "A": a, "B": b}
    if len(_ARENA_PAIRS) > 5000:
        _ARENA_PAIRS.pop(next(iter(_ARENA_PAIRS)))
    return {"pair_id": pid, "case_id": c["id"], "grid": ev["grid"], "mosaic": f"/static/cases/{c['id']}/mosaic.jpg",
            "A": ev["maps"][a], "B": ev["maps"][b],
            "question": "Which explanation better highlights the diagnostically relevant tissue?"}


class VoteIn(BaseModel):
    pair_id: str
    choice: Literal["A", "B", "tie"]


@app.post("/arena")
def arena_vote(v: VoteIn) -> dict:
    p = _ARENA_PAIRS.pop(v.pair_id, None)
    if p is None:
        raise HTTPException(404, "pair expired or already voted")
    winner = "tie" if v.choice == "tie" else p[v.choice]
    with session() as s:
        s.add(ArenaVote(case_id=p["case_id"], method_a=p["A"], method_b=p["B"], winner=winner))
        s.commit()
    return {"recorded": True, "revealed": {"A": METHOD_LABELS.get(p["A"], p["A"]), "B": METHOD_LABELS.get(p["B"], p["B"])},
            "winner": METHOD_LABELS.get(winner, winner)}


@app.get("/arena/stats")
def arena_leaderboard() -> dict:
    with session() as s:
        votes = [(r.method_a, r.method_b, r.winner) for r in s.exec(select(ArenaVote)).all()]
    stats = arena_stats(votes)
    for st in stats:
        st["label"] = METHOD_LABELS.get(st["method"], st["method"])
    return {"n_votes": len(votes), "leaderboard": stats}


# ----------------------------------------------------------------------------- docs
@app.get("/docs-md/{name}")
def doc_md(name: Literal["MODEL_CARD", "DATASHEET", "ARCHITECTURE", "DEMO_SCRIPT"]) -> PlainTextResponse:
    f = DOCS_DIR / f"{name}.md"
    if not f.exists():
        raise HTTPException(404, "document not found")
    return PlainTextResponse(f.read_text(encoding="utf-8"), media_type="text/markdown")


@app.post("/admin/reload")
def reload_cases() -> dict:
    store.clear_caches()
    return {"reloaded": True, "n_cases": len(store.index()["cases"])}


_ = Query, Path  # re-exported for type checkers
