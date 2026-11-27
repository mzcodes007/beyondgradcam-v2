"""Conformal coverage on synthetic data, calibration, OOD and risk–coverage sanity."""
import numpy as np
import pytest

from eval.metrics_cls import ece, sigmoid, stratified_auc
from trust import conformal as cf
from trust.calibration import apply_temperature, fit_temperature
from trust.ood import energy_score, mahalanobis_fit, mahalanobis_score, ood_metrics
from trust.uncertainty import risk_coverage


def synth(n, rng, temp=3.0):
    y = rng.integers(0, 2, n)
    z = (2 * y - 1) * 1.0 + rng.normal(0, 1.2, n)  # true logit
    return y, z * temp  # overconfident logits


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_conformal_coverage(method):
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(30):
        yc, zc = synth(500, rng)
        yt, zt = synth(2000, rng)
        pc, pt = sigmoid(zc), sigmoid(zt)
        if method == "lac":
            sets = cf.lac_sets(pt, cf.lac_fit(pc, yc, 0.1))
        else:
            sets = cf.aps_sets(pt, cf.aps_fit(pc, yc, 0.1))
        covs.append(cf.evaluate(sets, yt)["coverage"])
    assert np.mean(covs) >= 0.89  # marginal guarantee ≥ 1 − α (up to finite-sample noise)


def test_temperature_reduces_ece():
    rng = np.random.default_rng(1)
    yv, zv = synth(3000, rng)
    T = fit_temperature(zv, yv)
    # true posterior logit of the generator is 2z/σ² = z/0.72, so the ideal T is 3 × 0.72 ≈ 2.16
    assert T == pytest.approx(3.0 * 0.72, rel=0.1)
    yt, zt = synth(3000, rng)
    assert ece(yt, apply_temperature(zt, T)) < ece(yt, sigmoid(zt))


def test_ood_detects_shift():
    rng = np.random.default_rng(2)
    Z = rng.normal(0, 1, (400, 8))
    y = rng.integers(0, 2, 400)
    Z[y == 1] += 2
    st = mahalanobis_fit(Z, y)
    s_id = mahalanobis_score(rng.normal(0, 1, (200, 8)), st)
    s_ood = mahalanobis_score(rng.normal(6, 1, (200, 8)), st)
    assert ood_metrics(s_id, s_ood)["auroc"] > 0.95
    assert energy_score(np.array([[10.0, 0, 0]]))[0] < energy_score(np.array([[0.1, 0, 0]]))[0]


def test_risk_coverage_and_strat_auc():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.45, 0.55])
    rc = risk_coverage(y, p)
    assert rc["risk"][0] == 0.0
    bins = np.array([-1, 0, -1, 1])
    assert stratified_auc(y, p, bins, 2) == [1.0, 1.0]
