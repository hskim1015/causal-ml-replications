"""causalkit: small, tested helpers shared by the replication notebooks."""

from .dml import plr_crossfit
from .overlap import fit_propensity, overlap_summary, plot_overlap, trim_mask
from .aipw import aipw_scores, aipw_scores_from_cate, cluster_mean
from .compare import benchmark_table
from .did import att_gt, aggregate_event, overall_dynamic

__all__ = [
    "plr_crossfit",
    "fit_propensity",
    "overlap_summary",
    "plot_overlap",
    "trim_mask",
    "aipw_scores",
    "aipw_scores_from_cate",
    "cluster_mean",
    "benchmark_table",
    "att_gt",
    "aggregate_event",
    "overall_dynamic",
]
__version__ = "0.1.0"
