"""Group-time average treatment effects for staggered adoption (Callaway & Sant'Anna 2021).

Unconditional version (no covariates) with never-treated units as the comparison group and
a "varying" base period, matching the defaults of R's `did::att_gt(xformla = ~1)`:
    post-treatment cells (t >= g): base period g - 1
    pre-treatment cells  (t <  g): base period t - 1 (placebo pre-trend estimates)
Standard errors are analytic (two-sample variance of long differences), not the
multiplier bootstrap used by `did`, so they differ slightly from the package output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def att_gt(df: pd.DataFrame, y: str, group: str, unit: str, time: str, never: float = 0) -> pd.DataFrame:
    """ATT(g, t) for every treated cohort g and every period t after the first.

    df must be a balanced panel; `group` holds the first treatment period (never = `never`).
    Returns columns: group, time, base, att, se, n_treated, n_control, post.
    """
    wide = df.pivot(index=unit, columns=time, values=y)
    g_of = df.groupby(unit)[group].first().reindex(wide.index)
    periods = sorted(wide.columns)
    cohorts = sorted(g for g in g_of.unique() if g != never)
    ctrl = g_of == never
    rows = []
    for g in cohorts:
        treat = g_of == g
        for t in periods[1:]:
            base = g - 1 if t >= g else periods[periods.index(t) - 1]
            if base not in wide.columns:
                continue
            dy = wide[t] - wide[base]
            dt, dc = dy[treat], dy[ctrl]
            att = dt.mean() - dc.mean()
            se = np.sqrt(dt.var(ddof=1) / dt.size + dc.var(ddof=1) / dc.size)
            rows.append({"group": g, "time": t, "base": base, "att": att, "se": se,
                         "n_treated": int(dt.size), "n_control": int(dc.size), "post": t >= g})
    return pd.DataFrame(rows)


def aggregate_event(gt: pd.DataFrame) -> pd.DataFrame:
    """Event-study aggregation: average ATT(g, g+e) across cohorts, weighted by cohort size."""
    d = gt.assign(e=gt["time"] - gt["group"])
    out = (d.groupby("e")
             .apply(lambda x: np.average(x["att"], weights=x["n_treated"]), include_groups=False)
             .rename("att").reset_index())
    return out


def overall_dynamic(event: pd.DataFrame) -> float:
    """Overall effect from the dynamic aggregation: simple mean of event-time effects for e >= 0."""
    return float(event.loc[event["e"] >= 0, "att"].mean())
