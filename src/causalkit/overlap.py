"""Propensity-score overlap diagnostics and trimming."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_propensity(X, d, model=None) -> np.ndarray:
    """In-sample propensity scores (diagnostics only, not for estimation).

    Default model: L2-penalized logistic regression on standardized covariates.
    """
    if model is None:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(Cs=10, cv=5, max_iter=5000, scoring="neg_log_loss"),
        )
    return model.fit(X, d).predict_proba(X)[:, 1]


def overlap_summary(e, d, bounds=(0.1, 0.9)) -> pd.DataFrame:
    """Range of propensity scores by group and share of units outside `bounds`."""
    e = np.asarray(e, dtype=float)
    d = np.asarray(d).astype(int)
    lo, hi = bounds
    rows = []
    for g, name in [(0, "control"), (1, "treated")]:
        eg = e[d == g]
        rows.append({
            "group": name,
            "n": eg.size,
            "min": eg.min(),
            "median": np.median(eg),
            "max": eg.max(),
            f"share outside [{lo}, {hi}]": np.mean((eg < lo) | (eg > hi)),
        })
    return pd.DataFrame(rows).set_index("group")


def plot_overlap(e, d, ax=None, labels=("Control", "Treated"), logit=True, bins=50):
    """Overlaid histograms of propensity scores (log-odds scale by default)."""
    import matplotlib.pyplot as plt

    e = np.clip(np.asarray(e, dtype=float), 1e-6, 1 - 1e-6)
    d = np.asarray(d).astype(int)
    x = np.log(e / (1 - e)) if logit else e
    ax = ax or plt.subplots(figsize=(7, 3.5))[1]
    ax.hist(x[d == 0], bins=bins, alpha=0.5, density=True, label=labels[0])
    ax.hist(x[d == 1], bins=bins, alpha=0.6, density=True, label=labels[1])
    ax.set_xlabel("log-odds of propensity score" if logit else "propensity score")
    ax.legend()
    return ax


def trim_mask(e, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """Boolean mask keeping units with lo <= e <= hi (fixed-threshold trimming)."""
    e = np.asarray(e, dtype=float)
    return (e >= lo) & (e <= hi)
