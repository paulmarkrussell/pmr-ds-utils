"""Reusable data science helpers for notebooks.

Every public function starts with ``pmr_`` so that, in a notebook, calls into this
package are easy to tell apart from pandas, seaborn or statsmodels calls.
"""

from pmr_ds_utils.eda import (
    pmr_concentration_table,
    pmr_histogram_boxplot,
    pmr_summary_table,
)
from pmr_ds_utils.regression import (
    pmr_mae,
    pmr_mape,
    pmr_r2,
    pmr_rmse,
    pmr_vif_table,
)

__version__ = "0.1.0"

__all__ = [
    "pmr_concentration_table",
    "pmr_histogram_boxplot",
    "pmr_mae",
    "pmr_mape",
    "pmr_r2",
    "pmr_rmse",
    "pmr_summary_table",
    "pmr_vif_table",
]
