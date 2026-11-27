"""Template narrative uses only evidence numbers; grounding check rejects invented numbers."""
from core.provenance import DISCLAIMER
from xai.narrative import _numbers_in, grounded, template_report

EV = {
    "prediction": {"prob": 0.93, "prob_std": 0.02, "decision": "cancer", "conformal_set": ["cancer"],
                   "ood": {"flag": False}},
    "concepts": {"available": True, "concepts": [
        {"concept": "TUM", "name": "Colorectal adenocarcinoma epithelium", "activation": 0.82, "contribution": 2.1},
        {"concept": "NORM", "name": "Normal colonic mucosa", "activation": 0.4, "contribution": -0.7}]},
    "top_cells": [{"r": 1, "c": 2, "tissue_pred": "TUM", "attention": 0.3}],
    "counterfactual": {"found": True, "size": 4, "p_original": 0.93, "p_flipped": 0.41},
    "biomarkers": {"tumor_fraction_pred": 0.12, "tsr_pred": 0.6, "tsr_high_pred": True, "til_pred": 0.25},
}


def test_template_grounded_and_disclaimer():
    r = template_report(EV)
    assert r["text"].endswith(DISCLAIMER)
    allowed = _numbers_in(EV)
    for s in r["sentences"]:
        assert grounded(s, allowed), s
    assert "93%" in r["text"] and "4 most salient" in r["text"]


def test_grounding_rejects_invented_numbers():
    allowed = _numbers_in(EV)
    assert grounded("The probability is 93%.", allowed)
    assert not grounded("The tumor measures 37 mm.", allowed)
