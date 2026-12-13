"""Exploratory data analysis helpers: summary tables and distribution plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real

import matplotlib.pyplot as plt
import numpy as np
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


def pmr_correlation_groups(
    df: pd.DataFrame,
    target: str,
    standalone_below: float = 0.3,
) -> dict[str, list[str]]:
    """Sort the numeric columns into groups by how they move with the target.

    Reading down the target's column of a correlation matrix, the variables split into those
    negatively correlated with it and those positively correlated with it. This function makes
    that split, so the groups do not have to be typed in by hand.

    Parameters
    ----------
    df
        The data, including the target column.
    target
        The column code of the target.
    standalone_below
        A variable whose strongest correlation with any other variable is below this (ignoring
        sign) is too weakly related to anything to belong to either group, and is kept apart.

    Returns
    -------
    A dictionary of three lists of column codes, each in the order the columns appear in ``df``:

    * ``"moves_against_target"``: negatively correlated with the target.
    * ``"moves_with_target"``: positively correlated with the target, and the target itself.
    * ``"standalone"``: only weakly related to anything, or with no correlation to measure
      (for example a constant column).
    """
    corr = df.corr(numeric_only=True)
    if target not in corr.columns:
        raise ValueError(f"target {target!r} is not a numeric column of df")
    groups: dict[str, list[str]] = {
        "moves_against_target": [],
        "moves_with_target": [],
        "standalone": [],
    }
    for column in corr.columns:
        if column == target:
            groups["moves_with_target"].append(column)
            continue
        strongest = corr[column].drop(column).abs().max()
        with_target = corr.loc[column, target]
        if not strongest >= standalone_below or pd.isna(with_target) or with_target == 0:
            groups["standalone"].append(column)
        elif with_target < 0:
            groups["moves_against_target"].append(column)
        else:
            groups["moves_with_target"].append(column)
    return groups


def pmr_grouped_correlation_heatmap(
    df: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    names: Mapping[str, str] | None = None,
    title: str = "Correlation matrix, variables grouped",
    figsize: tuple[float, float] = (12, 8),
    cmap: str = "Spectral",
    target: str | None = None,
    standalone_below: float = 0.3,
) -> None:
    """Plot the correlation matrix with its variables reordered into groups.

    In a plain correlation heatmap the variables are in dataset order, so related variables
    are scattered and any wider pattern is hard to see. This draws the same correlations with
    the rows and columns moved so that each group sits together, and a black line between
    groups. Nothing is recalculated: only the order changes.

    Parameters
    ----------
    df
        The data. Correlations are calculated across all of its numeric columns.
    groups
        The groups, in the order they should appear: either a mapping of group label to a list
        of column codes, or simply a list of lists. Columns left out of every group are not
        shown. A column may appear only once. Leave it out and give ``target`` to have the
        groups worked out from the data.
    names
        Optional mapping of column code to business name, used for the axis labels.
    title, figsize, cmap
        Chart title, figure size in inches, and colour map. The colour scale always runs
        from -1 to +1, so two heatmaps can be compared.
    target, standalone_below
        Used only when ``groups`` is not given: the groups are then calculated with
        ``pmr_correlation_groups(df, target, standalone_below)``, i.e. variables that move
        against the target, variables that move with it, and standalone variables.
    """
    if groups is None:
        if target is None:
            raise ValueError("give either groups or target")
        groups = pmr_correlation_groups(df, target, standalone_below)
    group_lists = [list(g) for g in (groups.values() if isinstance(groups, Mapping) else groups)]
    group_lists = [group for group in group_lists if group]  # an empty group draws nothing
    order = [column for group in group_lists for column in group]
    if len(order) != len(set(order)):
        raise ValueError("a column appears in more than one group")
    missing = [column for column in order if column not in df.columns]
    if missing:
        raise ValueError(f"columns not in df: {missing}")

    grouped_corr = df.corr(numeric_only=True).loc[order, order]
    if names is not None:
        grouped_corr.index = grouped_corr.columns = _business_names(order, names)

    plt.figure(figsize=figsize)
    ax = sns.heatmap(grouped_corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1)
    # A line after each group except the last: the boundaries are the running totals.
    boundary = 0
    for group in group_lists[:-1]:
        boundary += len(group)
        ax.axhline(boundary, color="black", linewidth=2)
        ax.axvline(boundary, color="black", linewidth=2)
    plt.title(title)
    plt.show()


def pmr_target_correlation_table(
    df: pd.DataFrame,
    target: str,
    names: Mapping[str, str] | None = None,
    log_target: bool = False,
    limits: tuple[float, float] = (0.3, 0.6),
    curve_gap: float = 0.1,
) -> Styler:
    """Return how strongly each numeric feature is related to the target, strongest first.

    A single correlation figure per feature hides whether the relationship is a straight
    line, which linear regression assumes. This table puts the standard and the rank
    correlation side by side to show it.

    Parameters
    ----------
    df
        The data, including the target column.
    target
        The column code of the target. Every other numeric column is treated as a feature.
    names
        Optional mapping of column code to business name. When given, a ``Name`` column is
        added first and the target's name is used in column headings and the caption.
    log_target
        If True, add the correlation of each feature with ``log(target)``. Where it is
        stronger than the plain correlation, taking the log of the target makes the
        relationship more linear. The target must be positive.
    limits
        ``(moderate, strong)``. ``|correlation|`` at or above ``strong`` is "Strong"; at or
        above ``moderate`` is "Moderate"; otherwise "Weak".
    curve_gap
        A relationship is labelled "Curved" when the rank correlation is stronger than the
        standard one by at least this much.

    Returns
    -------
    A pandas Styler. The underlying DataFrame is available as ``.data``.

    Notes
    -----
    Columns:

    * ``correlation``: Pearson. How close the relationship is to a straight line.
    * ``rank correlation``: Spearman. Whether the target rises (or falls) consistently as the
      feature increases, whether or not the path is a straight line.
    * ``with log(target)``: only when ``log_target=True``.
    * ``explains alone %``: the correlation squared, as a percentage: the share of the
      variation in the target that this feature explains on its own.
    * ``strength`` and ``shape``: the labels described above.

    Colour key: green = strong, orange = moderate, grey = weak.
    """
    moderate_limit, strong_limit = limits
    target_name = names.get(target, target) if names is not None else target
    features = df.drop(columns=target).select_dtypes("number")
    target_values = df[target]

    table = pd.DataFrame({"correlation": features.corrwith(target_values)})
    if names is not None:
        table.insert(0, "Name", _business_names(table.index, names))
    table["rank correlation"] = features.corrwith(target_values, method="spearman")
    number_columns = ["correlation", "rank correlation"]
    if log_target:
        log_column = f"with log({target_name})"
        table[log_column] = features.corrwith(np.log(target_values))
        number_columns.append(log_column)
    table["explains alone %"] = table["correlation"] ** 2 * 100

    def describe_strength(correlation: float) -> str:
        if abs(correlation) >= strong_limit:
            return "Strong"
        if abs(correlation) >= moderate_limit:
            return "Moderate"
        return "Weak"

    table["strength"] = table["correlation"].map(describe_strength)
    gap = table["rank correlation"].abs() - table["correlation"].abs()
    table["shape"] = np.where(gap >= curve_gap, "Curved", "Close to linear")
    # key=abs sorts by size, ignoring the sign.
    table = table.sort_values("correlation", key=abs, ascending=False)

    colours = {"Strong": "green", "Moderate": "darkorange", "Weak": "gray"}

    def strength_colour(row: pd.Series) -> list[str]:
        return [_ROW_STYLE.format(colour=colours[row["strength"]])] * len(row)

    return (
        table.style.apply(strength_colour, axis=1)
        .format("{:+.2f}", subset=number_columns)
        .format("{:.0f}", subset=["explains alone %"])
        .set_caption(
            f"Relationship with {target_name}. Green: strong ({strong_limit:g} or more). "
            f"Orange: moderate ({moderate_limit:g} to {strong_limit:g}). Grey: weak."
        )
    )


def pmr_strong_pairs_table(
    df: pd.DataFrame,
    target: str | None = None,
    names: Mapping[str, str] | None = None,
    limits: tuple[float, float] = (0.7, 0.9),
) -> Styler:
    """Return every pair of numeric variables with a strong correlation, grouped by meaning.

    A strong correlation means two different things depending on the pair. Between a feature
    and the target it is good news: the feature helps to predict the target. Between two
    features it is a warning: they carry overlapping information (multicollinearity), which
    makes their individual regression coefficients unreliable.

    Parameters
    ----------
    df
        The data. Correlations are calculated across all of its numeric columns.
    target
        Optional column code of the target. Pairs that include it are grouped as
        "Link to <target>". Without it, every pair is treated as feature overlap.
    names
        Optional mapping of column code to business name. Variables are then shown as
        "Name (CODE)".
    limits
        ``(strong, very_strong)``. Pairs with ``|correlation|`` at or above ``strong`` are
        listed; feature pairs at or above ``very_strong`` are "Feature overlap: very strong".

    Returns
    -------
    A pandas Styler indexed by (Group, Variable 1, Variable 2), most serious group first and
    strongest pair first within each group. The DataFrame is available as ``.data``.

    Colour key: red = very strong overlap, orange = strong overlap, green = link to target.
    """
    strong_limit, very_strong_limit = limits
    corr = df.corr(numeric_only=True)

    def label(column) -> str:
        return f"{names.get(column, column)} ({column})" if names is not None else str(column)

    target_name = names.get(target, target) if names is not None and target is not None else target
    link_group = f"Link to {target_name}"
    very_strong_group, strong_group = "Feature overlap: very strong", "Feature overlap: strong"

    def describe_group(a, b, correlation: float) -> str:
        # A pair that includes the target is a useful predictor, not a multicollinearity problem.
        if target is not None and target in (a, b):
            return link_group
        return very_strong_group if abs(correlation) >= very_strong_limit else strong_group

    # The matrix is symmetric and its diagonal is always 1, so for each column only the columns
    # after it are checked. That lists every pair once and skips a variable paired with itself.
    strong_pairs = [
        (a, b, round(corr.loc[a, b], 2))
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1 :]
        if abs(corr.loc[a, b]) >= strong_limit
    ]
    pairs = pd.DataFrame(
        [
            {
                "Group": describe_group(a, b, r),
                "Variable 1": label(a),
                "Variable 2": label(b),
                "Correlation": r,
                "Direction": "Move together" if r > 0 else "Move in opposite directions",
            }
            for a, b, r in strong_pairs
        ],
        columns=["Group", "Variable 1", "Variable 2", "Correlation", "Direction"],
    )

    group_order = [very_strong_group, strong_group] + ([link_group] if target is not None else [])
    pairs["Group"] = pd.Categorical(pairs["Group"], categories=group_order, ordered=True)
    pairs = pairs.sort_values(
        ["Group", "Correlation"], key=lambda s: s if s.name == "Group" else -s.abs()
    )
    # All three are needed in the index so that every row has a unique label, which the Styler
    # requires. It also means each group name is shown once, with its pairs beside it.
    pairs = pairs.set_index(["Group", "Variable 1", "Variable 2"])

    colours = {very_strong_group: "red", strong_group: "darkorange", link_group: "green"}

    def group_colour(row: pd.Series) -> list[str]:
        # row.name is (Group, Variable 1, Variable 2), so row.name[0] is the group.
        return [_ROW_STYLE.format(colour=colours[row.name[0]])] * len(row)

    caption = "Red: very strong overlap between features. Orange: strong overlap."
    if target is not None:
        caption += f" Green: strong link to {target_name}."
    return (
        pairs.style.apply(group_colour, axis=1)
        .format("{:+.2f}", subset=["Correlation"])
        .set_caption(caption)
    )


def pmr_outlier_flags(series: pd.Series, multiple: float = 1.5) -> tuple[pd.Series, pd.Series]:
    """Flag the values lying more than ``multiple`` x IQR below Q1 or above Q3.

    Q1 and Q3 are the 25th and 75th percentiles (the edges of the box in a box plot) and the
    IQR is the distance between them. A multiple of 1.5 is the box plot rule for an outlier;
    3 is the usual rule for an extreme outlier.

    Returns
    -------
    ``(low, high)``: two True/False Series, for values below the lower fence and above the
    upper fence. They are returned separately so each side can be counted on its own;
    ``low | high`` gives all outliers.
    """
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return series < q1 - multiple * iqr, series > q3 + multiple * iqr


def pmr_outlier_table(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    names: Mapping[str, str] | None = None,
    valid_ranges: Mapping[str, tuple[float, float]] | None = None,
    segments: Mapping[str, pd.Series] | None = None,
    min_pattern: int = 5,
    normal_share: float = 0.7,
    row_label: str = "rows",
) -> Styler:
    """Count the outliers in each column and gather the evidence needed to judge them.

    For every column the table measures how many outliers there are, and then works through
    three rules to reach an outcome:

    1. **Valid**: is every value inside the range the measure can take? If not, it is a data
       error to correct or remove.
    2. **Mild or extreme**: are the outliers only between the 1.5 x IQR and 3 x IQR fences?
       Mild outliers are the ordinary tail of a distribution and are kept.
    3. **Explained**: for extreme outliers (beyond 3 x IQR), is there a pattern in the data
       that accounts for them? If so they are kept; if not, their influence on the model
       should be checked.

    Parameters
    ----------
    df
        The data.
    columns
        The columns to check. By default, every numeric column with more than two distinct
        values (a box plot rule is not meaningful for a 0/1 flag).
    names
        Optional mapping of column code to business name. When given, a ``Name`` column is
        added first.
    valid_ranges
        Optional mapping of column code to ``(lowest, highest)`` allowed value, for rule 1,
        for example ``(0, 100)`` for a percentage or ``(0, np.inf)`` for a measure that cannot
        be negative. A column left out is treated as valid whatever its values.
    segments
        Optional mapping of a label to a True/False Series marking a known group of rows, for
        example ``{"Legacy Industrial towns": is_legacy_industrial}``. If every extreme outlier
        of a column belongs to one segment, that is reported as the explanation.
    min_pattern
        The smallest number of extreme outliers that can count as a pattern. Fewer than this
        cannot be explained by one, however alike they are.
    normal_share
        The percentage of values the 1.5 x IQR rule flags in a normal distribution (about 0.7).
        It is the benchmark for the ``x normal`` column.
    row_label
        What one row of ``df`` represents, in the plural (for example "towns"). Used in the
        column heading and explanations.

    Returns
    -------
    A pandas Styler indexed by column code. The underlying DataFrame is available as ``.data``.

    Notes
    -----
    Columns:

    * ``All values valid``: rule 1.
    * ``Outliers``, ``% of <rows>``, ``Low side``, ``High side``: counts by the 1.5 x IQR rule.
    * ``x normal``: how many times more outliers than a normal distribution would produce. A
      figure well above 1 means the column is not normally distributed (typically skewed),
      not that it is full of mistakes.
    * ``Extreme``: the number beyond 3 x IQR.
    * ``What explains the extreme ones``: the first of these that applies. All of them belong
      to one of the ``segments``; all of them hold exactly the same value, which points to a
      recording limit (a cap); or over half of all rows share one value, so the IQR is very
      narrow and ordinary values fall far outside it.
    * ``Outcome``: the result of applying the three rules in order.

    Colour key: green = no outliers or mild only, orange = extreme but explained,
    red = needs action.
    """
    if columns is None:
        numeric = df.select_dtypes("number")
        columns = [column for column in numeric.columns if numeric[column].nunique() > 2]
    valid_ranges = valid_ranges or {}
    segments = segments or {}
    share_column = f"% of {row_label}"

    rows = []
    for column in columns:
        values = df[column]
        low, high = pmr_outlier_flags(values, 1.5)
        extreme_low, extreme_high = pmr_outlier_flags(values, 3)
        extreme = extreme_low | extreme_high

        # Rule 1: is every value inside the range this measure can take?
        lowest_allowed, highest_allowed = valid_ranges.get(column, (-np.inf, np.inf))
        all_valid = values.between(lowest_allowed, highest_allowed).all()

        # Rule 3: is there a pattern in the data that explains the extreme outliers?
        most_common_share = values.value_counts(normalize=True).iloc[0] * 100
        segment = next(
            (label for label, mask in segments.items() if (extreme & mask).sum() == extreme.sum()),
            None,
        )
        if extreme.sum() == 0:
            explanation = "-"
        elif extreme.sum() < min_pattern:
            explanation = f"None: too few {row_label} to be a pattern"
        elif segment is not None:
            explanation = f"All are {segment}"
        elif values[extreme].nunique() == 1:
            explanation = f"All sit at one value ({values[extreme].iloc[0]:g}), the cap"
        elif most_common_share > 50:
            explanation = (
                f"{most_common_share:.0f}% of {row_label} share one value, "
                "so the IQR is very narrow"
            )
        else:
            explanation = "None found"

        # Apply the rules in order to reach an outcome for this column.
        if not all_valid:
            outcome = "Invalid values: correct or remove"
        elif (low | high).sum() == 0:
            outcome = "No outliers"
        elif extreme.sum() == 0:
            outcome = "Mild only: keep"
        elif explanation.startswith("None"):
            outcome = "Extreme, unexplained: check influence"
        else:
            outcome = "Extreme, explained: keep"

        share = (low | high).mean() * 100
        row = {"Column": column}
        if names is not None:
            row["Name"] = names.get(column, column)
        row.update(
            {
                "All values valid": "Yes" if all_valid else "No",
                "Outliers": (low | high).sum(),
                share_column: share,
                "x normal": share / normal_share,
                "Low side": low.sum(),
                "High side": high.sum(),
                "Extreme": extreme.sum(),
                "What explains the extreme ones": explanation,
                "Outcome": outcome,
            }
        )
        rows.append(row)

    outliers = pd.DataFrame(rows).set_index("Column")

    def outcome_colour(row: pd.Series) -> list[str]:
        if row["Outcome"] in ("No outliers", "Mild only: keep"):
            colour = "green"
        elif row["Outcome"] == "Extreme, explained: keep":
            colour = "darkorange"
        else:
            colour = "red"
        return [_ROW_STYLE.format(colour=colour)] * len(row)

    return (
        outliers.style.apply(outcome_colour, axis=1)
        .format("{:.1f}", subset=[share_column, "x normal"])
        .set_caption(
            "Green: no outliers, or mild only. Orange: extreme outliers explained by a pattern. "
            "Red: needs action."
        )
    )
