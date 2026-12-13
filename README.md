# pmr-ds-utils

Reusable data science helpers for Jupyter notebooks: summary tables, distribution plots and
regression checks.

Every public function starts with `pmr_`, so in a notebook the calls that come from this
package are easy to tell apart from pandas, seaborn or statsmodels calls.

## Install

Pin to a tag, so a notebook keeps producing the same output after the package changes:

```python
%pip install -q "git+https://github.com/paulmarkrussell/pmr-ds-utils.git@v0.4.0"
```

```python
from pmr_ds_utils import (
    pmr_summary_table,
    pmr_concentration_table,
    pmr_histogram_boxplot,
    pmr_vif_table,
    pmr_rmse,
    pmr_mae,
    pmr_mape,
    pmr_r2,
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
| `pmr_outlier_table(df, columns=None, names=None, valid_ranges=None, segments=None, min_pattern=5, normal_share=0.7, row_label="rows")` | Counts outliers per column and works through three rules to an outcome |
| `pmr_outlier_flags(series, multiple=1.5)` | True/False flags for values beyond the low and high IQR fences |
| `pmr_correlation_groups(df, target, standalone_below=0.3)` | Sorts the columns into those that move against the target, those that move with it, and standalone ones |
| `pmr_grouped_correlation_heatmap(df, groups=None, names=None, title=..., target=None, standalone_below=0.3)` | Correlation heatmap with the variables reordered into groups, and a line between groups |
| `pmr_target_correlation_table(df, target, names=None, log_target=False, limits=(0.3, 0.6), curve_gap=0.1)` | Each feature's correlation with the target, strongest first, with strength and shape labels |
| `pmr_strong_pairs_table(df, target=None, names=None, limits=(0.7, 0.9))` | Every strongly correlated pair, grouped into feature overlap and links to the target |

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

**`pmr_outlier_table`** counts the outliers in each column by the box plot rule (1.5 x IQR)
and then judges them by three rules: are all values valid (`valid_ranges`), are the outliers
mild or extreme (beyond 3 x IQR), and is there a pattern that explains the extreme ones. The
patterns it looks for are: every extreme value belongs to a known group of rows (`segments`),
every extreme value is identical (a recording cap), or over half the rows share one value so
the IQR is very narrow. Fewer than `min_pattern` extreme values cannot count as a pattern.

```python
import numpy as np

pmr_outlier_table(
    df,
    names=column_names,
    valid_ranges={"AGE": (0, 100), "CRIM": (0, np.inf)},
    segments={"city-centre towns": df["RAD"] == 24},
    row_label="towns",
)
```

**`pmr_grouped_correlation_heatmap`** draws the usual correlation matrix with its rows and
columns moved so that each group sits together. Nothing is recalculated; related variables are
simply placed side by side so a wider pattern can be seen.

Give it a `target` and it works the groups out itself with **`pmr_correlation_groups`**:
variables negatively correlated with the target, variables positively correlated with it (and
the target), and "standalone" variables whose strongest correlation with any other variable is
below `standalone_below`.

```python
pmr_grouped_correlation_heatmap(df, target="MEDV", names=column_names)

# The same groups as lists of column codes, to print or reuse:
groups = pmr_correlation_groups(df, target="MEDV")
groups["moves_against_target"]
```

To choose the groups yourself, pass `groups` as a dictionary of group label to column codes (or
a list of lists), in the order the groups should appear.

```python
pmr_grouped_correlation_heatmap(
    df,
    groups={"Falls with price": ["CRIM", "NOX"], "Rises with price": ["RM", "MEDV"]},
    names=column_names,
)
```

**`pmr_target_correlation_table`** puts the standard (Pearson) and rank (Spearman) correlation
of each feature with the target side by side. Where the rank correlation is stronger by
`curve_gap` or more, the relationship is labelled "Curved": the feature moves with the target
more consistently than a straight line can capture. `log_target=True` adds the correlation with
the log of the target, to show whether a log transformation would help.

```python
pmr_target_correlation_table(df, target="MEDV", names=column_names, log_target=True)
```

**`pmr_strong_pairs_table`** lists every pair of variables whose correlation is at or above the
first limit. A pair of two features is a multicollinearity warning ("Feature overlap"); a pair
that includes the `target` is a useful predictor ("Link to ...").

```python
pmr_strong_pairs_table(df, target="MEDV", names=column_names)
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
| `pmr_model_performance(model, X_train, X_test, y_train, y_test, scales=None, limits=(5, 10))` | The four metrics on train and test, with a verdict and a naive baseline |

**`pmr_vif_table`** reports, for each feature, the VIF, the share of its variation the other
features already explain (`(1 - 1/VIF) * 100`), the two features it is most correlated with,
and a status. If `train` has no constant column, one is added for the calculation only.

```python
import statsmodels.api as sm

pmr_vif_table(sm.add_constant(X_train), names=column_names)
```

**`pmr_model_performance`** works with any fitted model that has a `predict` method. For each
metric it shows the train and test values, how much worse test is than train as a percentage
(with a verdict from `limits`), and the same metric for a naive baseline that predicts the
training median for every row. `scales` reports the metrics on more than one scale: for a model
fitted on a log target, the example below gives each metric on the log scale and converted back
to the original units.

```python
import numpy as np

pmr_model_performance(model, X_train, X_test, y_train, y_test, scales={"log": None, "$": np.exp})
```

## Development

```sh
uv sync
uv run ruff check .
uv run pytest
```

## Licence

MIT
