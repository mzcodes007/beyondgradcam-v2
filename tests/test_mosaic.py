"""MosaicWSI grammar, witness-rate schedule, anti-shortcut rule and GT biomarkers."""
import numpy as np
import pandas as pd
import pytest

from core.config import load_config
from core.tissue import BACK, CLASSES, DEB, LYM, STR, TUM
from data.mosaic import class_pools, generate_split, patch_split, slide_biomarkers, witness_bin


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("default")
    idx = pd.DataFrame({"patch_id": np.arange(9 * 400), "label": np.repeat(np.arange(9), 400)})
    pools = class_pools(idx)
    slides = generate_split(400, "nct100k", pools, cfg.mosaic, 42, "unit")
    return cfg, slides


def test_labels_and_balance(setup):
    cfg, slides = setup
    labels = [s["label"] for s in slides]
    assert abs(np.mean(labels) - 0.5) < 0.03
    for s in slides:
        tm = np.array(s["tissue_map"])
        assert s["label"] == int((tm == TUM).any())
        assert tm.shape == (cfg.mosaic.grid, cfg.mosaic.grid)


def test_benign_has_no_tumor_and_back_only_on_border(setup):
    _, slides = setup
    for s in slides:
        tm = np.array(s["tissue_map"])
        inner = tm[2:-2, 2:-2]
        assert not (inner == BACK).any(), "BACK must only appear at the grid border"
        if s["label"] == 0:
            assert not (tm == TUM).any()


def test_witness_bins_cover_schedule(setup):
    cfg, slides = setup
    bins = [s["witness_bin"] for s in slides if s["label"]]
    counts = np.bincount(bins, minlength=4)
    assert (counts > 0.15 * len(bins)).all(), counts  # every bin well populated
    assert max(s["tumor_fraction"] for s in slides) <= 0.40 + 1e-9
    tiny = [s for s in slides if s["label"] and np.sum(np.array(s["tissue_map"]) == TUM) == 1]
    assert tiny, "needle-in-haystack slides with a single tumor patch must exist"


def test_anti_shortcut_matched_rates(setup):
    _, slides = setup
    def rate(lbl, cls):
        sel = [s for s in slides if s["label"] == lbl]
        return np.mean([(np.array(s["tissue_map"]) == cls).any() for s in sel])
    assert abs(rate(0, STR) - rate(1, STR)) < 0.1
    assert abs(rate(0, DEB) - rate(1, DEB)) < 0.15


def test_patches_without_replacement_and_class_consistent(setup):
    _, slides = setup
    for s in slides[:50]:
        ids = np.array(s["patch_ids"]).ravel()
        tm = np.array(s["tissue_map"]).ravel()
        assert len(set(ids)) == len(ids)
        assert (ids // 400 == tm).all()  # id encodes class in the fixture


def test_biomarkers_hand_made():
    t = np.full((6, 6), CLASSES.index("NORM"))
    t[2, 2] = TUM
    t[1, 1:4] = STR
    t[3, 1:4] = LYM
    bm = slide_biomarkers(t, tsr_radius=1)
    assert bm["tumor_fraction"] == pytest.approx(1 / 36)
    assert bm["tsr"] == pytest.approx(3 / 4)       # 3 STR, 1 TUM within radius 1
    assert bm["tsr_high"] is True
    assert bm["til_score"] == pytest.approx(3 / 8)  # 3 of 8 neighbours are LYM
    assert witness_bin(0.0, [0, .01, .05, .15, .4]) == -1
    assert witness_bin(0.005, [0, .01, .05, .15, .4]) == 0
    assert witness_bin(0.2, [0, .01, .05, .15, .4]) == 3


def test_patch_split_stratified():
    idx = pd.DataFrame({"patch_id": np.arange(900), "label": np.repeat(np.arange(9), 100)})
    s = patch_split(idx, 0.85, 42)
    assert s.sum() == 9 * 85
