"""Simulation checks: each estimator should recover a known parameter."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from causalkit import (
    aipw_scores,
    aipw_scores_from_cate,
    benchmark_table,
    cluster_mean,
    overlap_summary,
    plr_crossfit,
    trim_mask,
)

RNG = np.random.default_rng(2026)


def test_plr_recovers_theta():
    n, theta = 4000, 2.0
    X = RNG.normal(size=(n, 5))
    d = X @ np.array([0.5, -0.3, 0.2, 0, 0]) + RNG.normal(size=n)
    y = theta * d + X @ np.array([1.0, 0.5, -0.5, 0.3, 0]) + RNG.normal(size=n)
    res = plr_crossfit(y, d, X, LinearRegression(), LinearRegression(), n_folds=5, seed=1)
    lo, hi = res.ci()
    assert lo < theta < hi
    assert abs(res.theta - theta) < 0.1


def test_plr_accepts_classifier_for_binary_treatment():
    n, theta = 4000, 1.0
    X = RNG.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-X[:, 0]))
    d = RNG.binomial(1, p)
    y = theta * d + X[:, 0] + RNG.normal(size=n)
    res = plr_crossfit(y, d, X, LinearRegression(), LogisticRegression(), seed=2)
    assert abs(res.theta - theta) < 0.15


def test_aipw_unbiased_with_true_nuisances():
    n, ate = 20000, 0.5
    x = RNG.normal(size=n)
    e = 1 / (1 + np.exp(-x))
    w = RNG.binomial(1, e)
    mu0, mu1 = x, x + ate
    y = np.where(w == 1, mu1, mu0) + RNG.normal(size=n)
    est, se = cluster_mean(aipw_scores(y, w, mu0, mu1, e))
    assert abs(est - ate) < 3 * se


def test_cate_parameterization_matches_mu_form():
    n = 500
    y, w = RNG.normal(size=n), RNG.binomial(1, 0.4, size=n)
    e, tau, m = np.full(n, 0.4), RNG.normal(size=n), RNG.normal(size=n)
    a = aipw_scores_from_cate(y, w, m, e, tau)
    b = aipw_scores(y, w, m - e * tau, m + (1 - e) * tau, e)
    np.testing.assert_allclose(a, b)


def test_cluster_mean_equal_weight():
    scores = np.array([1.0, 1.0, 1.0, 5.0])
    clusters = np.array(["a", "a", "a", "b"])
    est, _ = cluster_mean(scores, clusters, equal_weight=True)
    assert est == pytest.approx(3.0)  # (1 + 5) / 2, not the pooled mean 2.0
    est2, _ = cluster_mean(scores, clusters, equal_weight=False)
    assert est2 == pytest.approx(2.0)


def test_overlap_and_trim():
    e = np.array([0.02, 0.2, 0.5, 0.95])
    d = np.array([0, 0, 1, 1])
    assert trim_mask(e).tolist() == [False, True, True, False]
    summ = overlap_summary(e, d)
    assert summ.loc["treated", "max"] == pytest.approx(0.95)


def test_benchmark_table_gap():
    t = benchmark_table([{"label": "x", "estimate": 110, "se": 10, "benchmark": 100, "benchmark_se": 20}])
    assert t.loc["x", "gap"] == 10
    assert t.loc["x", "gap_in_benchmark_se"] == pytest.approx(0.5)


def _staggered_panel(seed=0, n=600):
    """Balanced panel 2003-2007, cohorts 2004/2006/never, true effect -0.1 per year since treatment."""
    rng = np.random.default_rng(seed)
    import pandas as pd
    units = np.arange(n)
    g = rng.choice([2004, 2006, 0], size=n, p=[0.3, 0.3, 0.4])
    rows = []
    alpha = rng.normal(size=n)
    for t in range(2003, 2008):
        exposure = np.where((g > 0) & (t >= g), t - g + 1, 0)
        y = alpha + 0.05 * (t - 2003) - 0.1 * exposure + rng.normal(scale=0.05, size=n)
        rows.append(pd.DataFrame({"unit": units, "year": t, "g": g, "y": y}))
    return pd.concat(rows, ignore_index=True)


def test_att_gt_recovers_dynamic_effects():
    from causalkit import att_gt, aggregate_event
    gt = att_gt(_staggered_panel(), y="y", group="g", unit="unit", time="year")
    ev = aggregate_event(gt).set_index("e")["att"]
    for e in range(0, 3):
        assert ev[e] == pytest.approx(-0.1 * (e + 1), abs=0.02)
    pre = gt.loc[~gt["post"], "att"]
    assert (pre.abs() < 0.02).all()  # no pre-trends by construction
