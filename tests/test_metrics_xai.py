"""Explanation metrics on hand-made toy maps where the right answer is known."""
import numpy as np
import pytest

from core.tissue import TUM
from eval.metrics_xai import (
    aopc_deletion,
    blr,
    insertion_auc,
    loc_iou,
    morphalign_at_r,
    pointing,
    region_coherence,
    smt,
    spearman,
)

NORM = 6


@pytest.fixture
def tmap():
    t = np.full((6, 6), NORM)
    t[2:4, 2:4] = TUM  # 4 tumor cells
    return t


def test_perfect_map(tmap):
    s = (tmap == TUM).astype(float)
    assert morphalign_at_r(s, tmap) == 1.0
    assert smt(s, tmap) == 1.0
    assert blr(s, tmap) == 0.0
    assert loc_iou(s, tmap) == 1.0
    assert pointing(s, tmap) == 1.0
    assert region_coherence(s, tmap) == pytest.approx(1.0)


def test_shifted_map(tmap):
    s = np.zeros((6, 6))
    s[3:5, 3:5] = 1.0  # overlaps 1 of 4 tumor cells, rest on the boundary ring
    assert morphalign_at_r(s, tmap) == 0.25
    assert loc_iou(s, tmap) == pytest.approx(1 / 7)
    assert smt(s, tmap) == 0.25
    assert blr(s, tmap) == 1.0  # all non-tumor mass sits on the ring


def test_blurred_map_leaks(tmap):
    s = (tmap == TUM).astype(float)
    s[1:5, 1:5] += 0.5
    s[2:4, 2:4] = 1.0
    assert 0 < blr(s, tmap) <= 1
    assert morphalign_at_r(s, tmap) == 1.0  # ranking still perfect
    assert smt(s, tmap) < 1.0


def test_uniform_and_no_tumor():
    t = np.full((4, 4), NORM)
    assert np.isnan(morphalign_at_r(np.ones((4, 4)), t))
    assert np.isnan(region_coherence(np.ones((4, 4)), t))


def test_faithfulness_and_spearman():
    assert aopc_deletion(np.array([0.9, 0.5, 0.1])) == pytest.approx(0.6)
    assert insertion_auc(np.array([0.0, 1.0, 1.0])) == pytest.approx(0.75)
    a = np.arange(10.0)
    assert spearman(a, a) == pytest.approx(1.0)
    assert spearman(a, -a) == pytest.approx(-1.0)
    assert spearman(a, np.zeros(10)) == 0.0
