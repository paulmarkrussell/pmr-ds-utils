"""Reusable data science helpers for notebooks.

Every public function starts with ``pmr_`` so that, in a notebook, calls into this
package are easy to tell apart from pandas, seaborn or statsmodels calls.
"""

from pmr_ds_utils.eda import (
    pmr_concentration_table,
    pmr_correlation_groups,
    pmr_grouped_correlation_heatmap,
    pmr_histogram_boxplot,
    pmr_outlier_flags,
    pmr_outlier_table,
    pmr_strong_pairs_table,
    pmr_summary_table,
    pmr_target_correlation_table,
)
from pmr_ds_utils.regression import (
    pmr_mae,
    pmr_mape,
    pmr_model_performance,
    pmr_r2,
    pmr_rmse,
    pmr_vif_table,
)

__version__ = "0.4.0"

__all__ = [
    "pmr_concentration_table",
    "pmr_correlation_groups",
    "pmr_grouped_correlation_heatmap",
    "pmr_histogram_boxplot",
    "pmr_mae",
    "pmr_mape",
    "pmr_model_performance",
    "pmr_outlier_flags",
    "pmr_outlier_table",
    "pmr_r2",
    "pmr_rmse",
    "pmr_strong_pairs_table",
    "pmr_summary_table",
    "pmr_target_correlation_table",
    "pmr_vif_table",
]
