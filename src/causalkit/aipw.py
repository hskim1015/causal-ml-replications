"""Augmented inverse-probability-weighted (doubly robust) scores and cluster aggregation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def aipw_scores(y, w, mu0, mu1, e, clip: float = 0.01) -> np.ndarray:
    """Doubly robust scores whose mean estimates the ATE.

    gamma_i = mu1 - mu0 + W (Y - mu1) / e - (1 - W)(Y - mu0) / (1 - e)
    """
    y, w, mu0, mu1 = (np.asarray(a, dtype=float) for a in (y, w, mu0, mu1))
    e = np.clip(np.asarray(e, dtype=float), clip, 1 - clip)
    return mu1 - mu0 + w * (y - mu1) / e - (1 - w) * (y - mu0) / (1 - e)


def aipw_scores_from_cate(y, w, m_hat, e, tau, clip: float = 0.01) -> np.ndarray:
    """AIPW scores from the R-learner parameterization used by causal forests.

    With m(x) = E[Y|X] and tau(x) the CATE: mu0 = m - e*tau, mu1 = m + (1 - e)*tau.
    """
    m_hat, tau = np.asarray(m_hat, dtype=float), np.asarray(tau, dtype=float)
    e = np.clip(np.asarray(e, dtype=float), clip, 1 - clip)
    return aipw_scores(y, w, m_hat - e * tau, m_hat + (1 - e) * tau, e, clip=clip)


def cluster_mean(scores, clusters=None, equal_weight: bool = True) -> tuple[float, float]:
    """Mean of scores with a cluster-robust standard error.

    equal_weight=True averages cluster means (each cluster counts once), mirroring
    grf's `equalize.cluster.weights = TRUE`. With clusters=None, the usual iid SE.
    """
    s = np.asarray(scores, dtype=float)
    if clusters is None:
        return float(s.mean()), float(s.std(ddof=1) / np.sqrt(s.size))
    g = pd.Series(s).groupby(np.asarray(clusters))
    if equal_weight:
        cm = g.mean()
        return float(cm.mean()), float(cm.std(ddof=1) / np.sqrt(cm.size))
    est = s.mean()
    sums = g.apply(lambda x: np.sum(x - est))
    k = sums.size
    se = np.sqrt(k / (k - 1) * np.sum(sums**2)) / s.size
    return float(est), float(se)
