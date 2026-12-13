"""Exploratory data analysis helpers: summary tables and distribution plots."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pandas.io.formats.style import Styler

# One CSS rule per row keeps coloured text readable: 600 is semi-bold.
_ROW_STYLE = "color: {colour}; font-weight: 600"


def _business_names(columns, names: Mapping[str, str]) -> list:
    """Look up the business name of each column, falling back to the column code."""
    return [names.get(column, column) for column in columns]


def pmr_summary_table(
    df: pd.DataFrame,
    names: Mapping[str, str] | None = None,
    skew_limits: tuple[float, float] = (0.5, 2),
) -> Styler:
    """Return ``df.describe().T`` extended with skew, outliers % and a colour-coded shape label.

    ``describe()`` gives eight numbers per column, and spotting a skewed column means comparing
    the mean with the median and the quartiles with the min and max, row by row. This table
    calculates that once and colours each row, so the unusual columns stand out at a glance.

    Parameters
    ----------
    df
        The data to summarise. Only numeric columns are included, as with ``describe()``.
    names
        Optional mapping of column code to business name. When given, a ``Name`` column is
        added first. Columns missing from the mapping show their column code.
    skew_limits
        ``(symmetric, high)``. A column with ``|skew|`` below ``symmetric`` is labelled
        "Roughly symmetric", one above ``high`` is "Highly left/right-skewed", and anything
        in between is "Left/Right-skewed".

    Returns
    -------
    A pandas Styler. The underlying DataFrame is available as ``.data``.

    Notes
    -----
    Columns added to the standard ``describe()`` output:

    * ``skew``: 0 is symmetric; positive means a long tail of high values (mean above median);
      negative means a long tail of low values.
    * ``outliers %``: share of rows more than 1.5 x IQR below Q1 or above Q3, the same rule a
      box plot uses to draw its whiskers.
    * ``shape``: the skew figure as a plain-English label. Columns with exactly two distinct
      values are labelled "Binary flag", because the skew of a 0/1 flag reflects how the rows
      are split between the two values, not an unusual distribution.

    Colour key: green = roughly symmetric, orange = skewed, red = highly skewed,
    grey = binary flag.
    """
    numeric = df.select_dtypes("number")
    if numeric.shape[1] == 0:
        raise ValueError("df has no numeric columns to summarise")
    symmetric_limit, high_limit = skew_limits

    # describe() returns one column per variable; .T flips it so each variable is a row.
    summary = numeric.describe().T
    if names is not None:
        summary.insert(0, "Name", _business_names(summary.index, names))

    summary["skew"] = numeric.skew()

    # The mean of True/False values is the proportion that are True, so .mean() * 100 gives
    # the percentage of rows that are outliers in each column.
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    summary["outliers %"] = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).mean() * 100

    is_binary = numeric.nunique() == 2

    def describe_shape(column) -> str:
        if is_binary[column]:
            return "Binary flag"
        skew = summary.loc[column, "skew"]
        if abs(skew) < symmetric_limit:
            return "Roughly symmetric"
        direction = "right" if skew > 0 else "left"
        if abs(skew) > high_limit:
            return f"Highly {direction}-skewed"
        return f"{direction.capitalize()}-skewed"

    summary["shape"] = [describe_shape(column) for column in summary.index]

    def shape_colour(row: pd.Series) -> list[str]:
        if row["shape"] == "Binary flag":
            colour = "gray"
        elif row["shape"] == "Roughly symmetric":
            colour = "green"
        elif row["shape"].startswith("Highly"):
            colour = "red"
        else:
            colour = "darkorange"
        return [_ROW_STYLE.format(colour=colour)] * len(row)

    text_columns = [column for column in ("Name", "count", "shape") if column in summary.columns]
    return (
        summary.style.apply(shape_colour, axis=1)
        .format("{:.2f}", subset=summary.columns.drop(text_columns))
        .format("{:.0f}", subset=["count"])
        .set_caption(
            f"Green: |skew| < {symmetric_limit:g}. Orange: {symmetric_limit:g} to {high_limit:g}. "
            f"Red: above {high_limit:g}. Grey: binary flag, skew not meaningful."
        )
    )


def pmr_concentration_table(
    df: pd.DataFrame,
    names: Mapping[str, str] | None = None,
    limits: tuple[float, float] = (20, 50),
) -> Styler:
    """Return the distinct-value count of each column and how concentrated it is on one value.

    A summary table describes the overall shape of each column. It cannot show when a large
    block of rows share exactly the same value: a column can look symmetric and still have a
    quarter of its rows on one number. This table checks that.

    Parameters
    ----------
    df
        The data to check. All columns are included.
    names
        Optional mapping of column code to business name. When given, a ``Name`` column is
        added first. Columns missing from the mapping show their column code.
    limits
        ``(concentrated, high)`` as percentages of rows. A column whose most common value
        covers at least ``concentrated`` % of rows is "Concentrated"; more than ``high`` % is
        "Highly concentrated"; otherwise "Spread out".

    Returns
    -------
    A pandas Styler. The underlying DataFrame is available as ``.data``.

    Notes
    -----
    Columns with exactly two distinct values are labelled "Binary flag": with only two
    possible values, one of them always covers at least half of the rows.

    Colour key: green = spread out, orange = concentrated, red = highly concentrated,
    grey = binary flag.
    """
    concentrated_limit, high_limit = limits

    values = pd.DataFrame({"distinct values": df.nunique()})
    if names is not None:
        values.insert(0, "Name", _business_names(values.index, names))

    # mode() returns the most frequent value(s) per column; the first row holds one per column.
    values["most common value"] = df.mode().iloc[0]
    # Compare every row with its column's most common value; the mean of True/False is a share.
    values["% of rows"] = (df == values["most common value"]).mean() * 100

    def describe_pattern(column) -> str:
        if values.loc[column, "distinct values"] == 2:
            return "Binary flag"
        share = values.loc[column, "% of rows"]
        if share > high_limit:
            return "Highly concentrated"
        if share >= concentrated_limit:
            return "Concentrated"
        return "Spread out"

    values["pattern"] = [describe_pattern(column) for column in values.index]

    colours = {
        "Binary flag": "gray",
        "Spread out": "green",
        "Concentrated": "darkorange",
        "Highly concentrated": "red",
    }

    def pattern_colour(row: pd.Series) -> list[str]:
        return [_ROW_STYLE.format(colour=colours[row["pattern"]])] * len(row)

    def tidy_value(value) -> str:
        # "{:g}" drops trailing zeros, so 24.0 shows as 24 and 20.2 as 20.2.
        if isinstance(value, Real) and not isinstance(value, bool):
            return f"{value:g}"
        return str(value)

    return (
        values.style.apply(pattern_colour, axis=1)
        .format(tidy_value, subset=["most common value"])
        .format("{:.1f}", subset=["% of rows"])
        .set_caption(
            f"Green: spread out. Orange: one value covers {concentrated_limit:g}% to "
            f"{high_limit:g}% of rows. Red: over {high_limit:g}%. Grey: binary flag."
        )
    )


def pmr_histogram_boxplot(
    data: pd.DataFrame,
    feature: str,
    names: Mapping[str, str] | None = None,
    figsize: tuple[float, float] = (10, 5),
    bins: int = 30,
) -> None:
    """Plot a boxplot (top) and a histogram with KDE (bottom) for one numeric feature.

    The mean (green dashed) and median (black solid) are marked on the histogram, and the
    skewness is shown in the title. The two charts share an x-axis, so the box and whiskers
    line up with the bars below them.

    Parameters
    ----------
    data
        The DataFrame holding the feature.
    feature
        The column to plot.
    names
        Optional mapping of column code to business name, used in the title and x-axis label.
        Without it, or for a column missing from it, the column code is used.
    figsize, bins
        Figure size in inches and the number of histogram bins.
    """
    name = names.get(feature, feature) if names is not None else feature
    _, (ax_box, ax_hist) = plt.subplots(
        nrows=2, sharex=True, gridspec_kw={"height_ratios": (0.25, 0.75)}, figsize=figsize
    )
    sns.boxplot(data=data, x=feature, ax=ax_box, showmeans=True, color="lightblue")
    sns.histplot(data=data, x=feature, kde=True, ax=ax_hist, bins=bins)
    ax_hist.axvline(data[feature].mean(), color="green", linestyle="--", label="Mean")
    ax_hist.axvline(data[feature].median(), color="black", linestyle="-", label="Median")
    ax_hist.legend()
    ax_box.set_title(f"Distribution of {name} (skewness = {data[feature].skew():.2f})")
    # Name plus column code, so the chart can be traced back to the data.
    ax_hist.set_xlabel(f"{name} ({feature})" if name != feature else feature)
    plt.show()
