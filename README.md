# pmr-ds-utils

Reusable data science helpers for Jupyter notebooks: summary tables, distribution plots and
regression checks.

Every public function starts with `pmr_`, so in a notebook the calls that come from this
package are easy to tell apart from pandas, seaborn or statsmodels calls.

## Install

Pin to a tag, so a notebook keeps producing the same output after the package changes:

```python
%pip install -q "git+https://github.com/paulmarkrussell/pmr-ds-utils.git@v0.1.0"
```

```python
from pmr_ds_utils import (
    pmr_summary_table,
    pmr_concentration_table,
    pmr_histogram_boxplot,
    pmr_vif_table,
    pmr_rmse, pmr_mae, pmr_mape, pmr_r2,
)
```

Requires Python 3.10+ with pandas, numpy, matplotlib, seaborn, statsmodels and jinja2.

## Functions

All functions take an optional `names` dictionary mapping column codes to readable names
(for example `{"CRIM": "Crime Rate"}`), which is shown in tables and chart titles.

### Exploratory data analysis ([`eda.py`](src/pmr_ds_utils/eda.py))

| Function | What it does |
| --- | --- |
| `pmr_summary_table(df, names=None, skew_limits=(0.5, 2))` | `df.describe().T` plus three columns, with rows colour-coded by shape |
| `pmr_concentration_table(df, names=None, limits=(20, 50))` | Distinct values per column and the share of rows on the most common value |
| `pmr_histogram_boxplot(data, feature, names=None, figsize=(10, 5), bins=30)` | Box plot above a histogram with KDE, mean and median marked |

**`pmr_summary_table`** exists because `describe()` is deliberately minimal: it returns count,
mean, standard deviation, min, quartiles and max, and nothing else. Judging whether a column is
skewed then means comparing the mean with the median, row by row. This function adds:

- `skew`: 0 is symmetric; positive is a long tail of high values; negative a long tail of low values.
- `outliers %`: the share of rows more than 1.5 x IQR below Q1 or above Q3 (the box plot rule).
- `shape`: the skew as a label. Below the first limit is "Roughly symmetric", above the second
  is "Highly skewed". Columns with two distinct values are labelled "Binary flag", because the
  skew of a 0/1 flag only reflects how the rows are split.

```python
pmr_summary_table(df, names=column_names)
```

**`pmr_concentration_table`** catches what a summary table cannot: a column can look symmetric
and still have a quarter of its rows on one value.

```python
pmr_concentration_table(df, names=column_names)
```

```python
pmr_histogram_boxplot(df, "CRIM", names=column_names)
```

The table functions return a pandas `Styler`. The numbers behind it are in `.data`:

```python
pmr_summary_table(df).data["skew"]
```

### Regression ([`regression.py`](src/pmr_ds_utils/regression.py))

| Function | What it does |
| --- | --- |
| `pmr_vif_table(train, names=None, const="const", limits=(5, 10))` | Variance inflation factor of every feature, colour-coded, highest first |
| `pmr_rmse(actual, predicted)` | Root mean squared error |
| `pmr_mae(actual, predicted)` | Mean absolute error |
| `pmr_mape(actual, predicted)` | Mean absolute percentage error |
| `pmr_r2(actual, predicted)` | R-squared |

**`pmr_vif_table`** reports, for each feature, the VIF, the share of its variation the other
features already explain (`(1 - 1/VIF) * 100`), the two features it is most correlated with,
and a status. If `train` has no constant column, one is added for the calculation only.

```python
import statsmodels.api as sm

pmr_vif_table(sm.add_constant(X_train), names=column_names)
```

## Development

```sh
uv sync
uv run ruff check .
uv run pytest
```

## Licence

MIT
