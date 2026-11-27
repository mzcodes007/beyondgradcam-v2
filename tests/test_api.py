"""API smoke tests against the installed artifacts (skipped if none are installed)."""
import io
import os
import tempfile
from pathlib import Path

import pytest

ART = Path(__file__).resolve().parents[1] / "artifacts"
pytestmark = pytest.mark.skipif(not (ART / "demo_cases" / "index.json").exists(),
                                reason="no artifacts installed (run make smoke)")


@pytest.fixture(scope="module")
def client():
    os.environ["APP_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")
    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def case_id(client):
    return client.get("/cases").json()["cases"][0]["id"]


def test_health_meta(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["n_cases"] > 0
    assert "Research use only" in h["disclaimer"]
    m = client.get("/meta").json()
    assert len(m["classes"]) == 9


def test_case_and_patch(client, case_id):
    ev = client.get(f"/cases/{case_id}").json()
    assert "morphsal" in ev["maps"] and ev["prediction"]["decision"] in ("cancer", "benign", "defer")
    G = ev["grid"]
    assert len(ev["maps"]["morphsal"]) == G
    r, c = ev["top_cells"][0]["r"], ev["top_cells"][0]["c"]
    p = client.get(f"/patch/{case_id}/{r}/{c}/explain").json()
    assert p["tissue_pred"] in ev["tissue_probs"] or len(p["tissue_probs"]) == 9
    assert client.get(f"/patch/{case_id}/99/99/explain").status_code == 400
    assert client.get("/cases/does_not_exist").status_code == 404
    assert client.get("/cases/..%2F..%2Fetc").status_code == 404


def test_static_and_pdf(client, case_id):
    assert client.get(f"/static/cases/{case_id}/mosaic.jpg").status_code == 200
    pdf = client.get(f"/report/{case_id}.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


def test_benchmarks(client):
    b = client.get("/benchmarks").json()
    assert "headline" in b and b["report_md"]


def test_feedback_and_queue(client, case_id):
    r = client.post("/feedback", json={"case_id": case_id, "r": 0, "c": 0, "kind": "missed"})
    assert r.status_code == 200
    assert client.post("/feedback", json={"case_id": case_id, "r": 0, "c": 0, "kind": "bogus"}).status_code == 422
    assert any(f["case_id"] == case_id for f in client.get("/feedback").json()["items"])
    assert "case_id" in client.get("/feedback.csv").text
    q = client.get("/active-learning").json()["queue"]
    assert q[0]["priority"] >= q[-1]["priority"]


def test_arena(client):
    pair = client.get("/arena").json()
    assert "A" in pair and "B" in pair and "method" not in str(pair.keys())
    v = client.post("/arena", json={"pair_id": pair["pair_id"], "choice": "A"}).json()
    assert v["recorded"]
    assert client.post("/arena", json={"pair_id": pair["pair_id"], "choice": "A"}).status_code == 404
    assert client.get("/arena/stats").json()["n_votes"] >= 1


def test_upload_mosaic(client):
    from PIL import Image

    files = []
    for k in range(4):
        b = io.BytesIO()
        Image.new("RGB", (224, 224), (200 - 20 * k, 120, 180)).save(b, format="PNG")
        files.append(("files", (f"p{k}.png", b.getvalue(), "image/png")))
    j = client.post("/analyze", files=files)
    if j.status_code == 503:
        pytest.skip("no live models")
    jid = j.json()["job_id"]
    import time

    for _ in range(240):
        st = client.get(f"/jobs/{jid}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    cid = st["result"]["case_id"]
    try:
        ev = client.get(f"/cases/{cid}").json()
        assert ev["grid"] == 2 and ev["disclaimer"]
        assert client.post("/analyze", files=[("files", ("x.txt", b"hi", "text/plain"))]).status_code == 400
    finally:
        import shutil

        shutil.rmtree(ART / "uploads" / cid, ignore_errors=True)  # do not leave test uploads in the library
