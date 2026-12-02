"""Hand-coded double/debiased ML for the partially linear model.

Kept deliberately short so the estimator is transparent; DoubleML is used in the
notebooks as the reference implementation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.model_selection import KFold


@dataclass
class PLRResult:
    theta: float
    se: float
    res_y: np.ndarray
    res_d: np.ndarray

    def ci(self, z: float = 1.96) -> tuple[float, float]:
        return self.theta - z * self.se, self.theta + z * self.se


def _predict(model, X):
    if is_classifier(model):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def plr_crossfit(y, d, X, ml_l, ml_m, n_folds: int = 5, seed: int = 0) -> PLRResult:
    """Cross-fitted partialling-out estimator of theta in Y = theta*D + g(X) + e.

    ml_l predicts E[Y|X]; ml_m predicts E[D|X] (a classifier is allowed for binary D).
    Standard error from the Neyman-orthogonal score (Chernozhukov et al. 2018, DML2).
    """
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    X = np.asarray(X)
    res_y = np.empty_like(y)
    res_d = np.empty_like(d)
    for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        res_y[test] = y[test] - clone(ml_l).fit(X[train], y[train]).predict(X[test])
        m = clone(ml_m).fit(X[train], d[train])
        res_d[test] = d[test] - _predict(m, X[test])
    theta = float(res_d @ res_y / (res_d @ res_d))
    psi = res_d * (res_y - theta * res_d)
    se = float(np.sqrt(np.mean(psi**2) / np.mean(res_d**2) ** 2 / len(y)))
    return PLRResult(theta, se, res_y, res_d)
