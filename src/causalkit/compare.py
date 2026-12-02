"""Side-by-side comparison of replication estimates with published benchmarks."""
from __future__ import annotations

import pandas as pd


def benchmark_table(rows, digits: int = 0) -> pd.DataFrame:
    """Build a comparison table.

    rows: iterable of dicts with keys
        label, estimate, se, benchmark, benchmark_se (the last two may be None).
    Adds the gap to the benchmark in estimate units and in benchmark standard errors.
    """
    df = pd.DataFrame(list(rows))
    for col in ("se", "benchmark", "benchmark_se"):
        if col not in df:
            df[col] = None
    df = df[["label", "estimate", "se", "benchmark", "benchmark_se"]].astype(
        {"estimate": float, "se": float, "benchmark": float, "benchmark_se": float}
    )
    df["gap"] = df["estimate"] - df["benchmark"]
    df["gap_in_benchmark_se"] = df["gap"] / df["benchmark_se"]
    return df.set_index("label").round({"estimate": digits, "se": digits, "benchmark": digits,
                                         "benchmark_se": digits, "gap": digits,
                                         "gap_in_benchmark_se": 2})
