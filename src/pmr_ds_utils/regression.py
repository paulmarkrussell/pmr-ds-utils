"""Regression helpers: multicollinearity check and error metrics."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler
from statsmodels.stats.outliers_influence import variance_inflation_factor


def pmr_vif_table(
    train: pd.DataFrame,
    names: Mapping[str, str] | None = None,
    const: str = "const",
    limits: tuple[float, float] = (5, 10),
) -> Styler:
    """Return a colour-coded table of the variance inflation factor (VIF) of every feature.

    The VIF of a feature is ``1 / (1 - R-squared)`` from predicting that feature from all the
    others. A high VIF means the feature carries information the others already hold, which
    makes its regression coefficient unstable.

    Parameters
    ----------
    train
        The feature matrix. If it has no ``const`` column, a constant is added for the
        calculation only, because VIF is misleading without an intercept.
    names
        Optional mapping of column code to business name. When given, a ``Name`` column is
        added first and the "Most closely related to" column uses the names.
    const
        Name of the constant (intercept) column. It is used in the calculation and left out
        of the table, since it is not a feature.
    limits
        ``(high, very_high)``. A VIF at or above ``high`` is "High"; at or above
        ``very_high`` it is "Very high"; otherwise "Acceptable".

    Returns
    -------
    A pandas Styler sorted by VIF, highest first. The DataFrame is available as ``.data``.

    Notes
    -----
    Columns:

    * ``VIF``
    * ``Explained by other features %``: ``(1 - 1 / VIF) * 100``, the share of this feature's
      variation the other features can already explain. A VIF of 5 is 80%, and 10 is 90%.
    * ``Most closely related to``: the two other features it is most strongly correlated
      with, with the correlation in brackets. VIF says how much a feature overlaps with the
      others, but not which ones.
    * ``Status``

    Colour key: green = acceptable, orange = high, red = very high.
    """
    high_limit, very_high_limit = limits
    if const not in train.columns:
        train = train.copy()
        train.insert(0, const, 1.0)

    def name_of(column) -> str:
        return names.get(column, column) if names is not None else column

    vif = pd.DataFrame(index=train.columns)
    vif["VIF"] = [variance_inflation_factor(train.values, i) for i in range(train.shape[1])]
    vif = vif.drop(index=const)
    if names is not None:
        vif.insert(0, "Name", [name_of(column) for column in vif.index])
    vif["Explained by other features %"] = (1 - 1 / vif["VIF"]) * 100

    correlations = train.drop(columns=const).corr()

    def closest_features(column) -> str:
        # abs() ranks by strength whether the sign is + or -.
        strongest = correlations[column].drop(column).abs().nlargest(2).index
        return ", ".join(
            f"{name_of(other)} ({correlations.loc[column, other]:+.2f})" for other in strongest
        )

    vif["Most closely related to"] = [closest_features(column) for column in vif.index]
    vif["Status"] = np.where(
        vif["VIF"] >= very_high_limit,
        "Very high",
        np.where(vif["VIF"] >= high_limit, "High", "Acceptable"),
    )
    vif = vif.sort_values("VIF", ascending=False)

    colours = {"Acceptable": "green", "High": "darkorange", "Very high": "red"}

    def status_colour(row: pd.Series) -> list[str]:
        return [f"color: {colours[row['Status']]}; font-weight: 600"] * len(row)

    return (
        vif.style.apply(status_colour, axis=1)
        .format("{:.2f}", subset=["VIF"])
        .format("{:.0f}", subset=["Explained by other features %"])
        .set_caption(
            f"Green: VIF below {high_limit:g}. Orange: {high_limit:g} to {very_high_limit:g}. "
            f"Red: {very_high_limit:g} or more."
        )
    )


def pmr_rmse(actual, predicted) -> float:
    """Root mean squared error: the typical size of an error, in the units of the target.

    Squaring before averaging makes large errors count for more than small ones.
    """
    return np.sqrt(np.mean((actual - predicted) ** 2))


def pmr_mae(actual, predicted) -> float:
    """Mean absolute error: the average size of an error, in the units of the target."""
    return np.mean(np.abs(actual - predicted))


def pmr_mape(actual, predicted) -> float:
    """Mean absolute percentage error: the average error as a percentage of the actual value.

    Not defined when any actual value is zero.
    """
    return np.mean(np.abs((actual - predicted) / actual)) * 100


def pmr_r2(actual, predicted) -> float:
    """R-squared: the share of the variation in the actual values that the predictions explain.

    1 is a perfect fit; 0 is no better than always predicting the mean; it can be negative.
    """
    return 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)


# Each measure, the function that calculates it, and whether a higher or a lower value is better.
_METRICS = [
    ("R-squared", pmr_r2, "Higher"),
    ("RMSE", pmr_rmse, "Lower"),
    ("MAE", pmr_mae, "Lower"),
    ("MAPE %", pmr_mape, "Lower"),
]


def pmr_model_performance(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    scales: Mapping[str, Callable | None] | None = None,
    limits: tuple[float, float] = (5, 10),
) -> Styler:
    """Return a colour-coded table comparing a regression model on training and test data.

    One row per measure (R-squared, RMSE, MAE, MAPE). Each row compares the test result with
    the training result, to show overfitting, and with a naive baseline, to show whether the
    model is useful at all.

    Parameters
    ----------
    model
        Any fitted model with a ``predict(X)`` method (statsmodels or scikit-learn).
    X_train, X_test, y_train, y_test
        The features and target of the training and test sets, in the form the model expects.
    scales
        The scales to report on, as a mapping of label to a function that converts the target
        and the predictions to that scale (``None`` for no conversion). For a model fitted on
        a log target, ``{"log": None, "$k": np.exp}`` reports every measure twice: on the log
        scale and converted back to the original units. The label is added to the measure
        name, for example "RMSE ($k)". By default the measures are reported once, as fitted.
    limits
        ``(similar, a_little)`` in %. A test result no more than ``similar`` % worse than
        train is "Similar or better"; up to ``a_little`` % worse is "A little worse";
        beyond that is "Clearly worse".

    Returns
    -------
    A pandas Styler indexed by measure. The underlying DataFrame is available as ``.data``.

    Notes
    -----
    Columns:

    * ``Better when``: whether a higher or a lower value of the measure is better.
    * ``Train``, ``Test``, ``Difference`` (test minus train).
    * ``Test worse than train by %``: the change from train to test as a percentage of the
      train value, signed so that a positive number always means "worse".
    * ``Test compared with train``: the verdict from ``limits``.
    * ``Naive baseline (test)``: the same measure for a model that ignores every feature and
      predicts the median of the training target for every row. A useful model must beat it
      clearly.

    Colour key: green = similar or better, orange = a little worse, red = clearly worse.
    """
    similar_limit, a_little_limit = limits
    if scales is None:
        scales = {"": None}

    rows = []
    for scale, convert in scales.items():
        if convert is None:

            def convert(values):
                return values

        train_actual, train_predicted = convert(y_train), convert(model.predict(X_train))
        test_actual, test_predicted = convert(y_test), convert(model.predict(X_test))
        baseline_prediction = np.full(len(test_actual), np.median(train_actual))
        for name, function, better_when in _METRICS:
            train = function(train_actual, train_predicted)
            test = function(test_actual, test_predicted)
            baseline = function(test_actual, baseline_prediction)
            # The sign is flipped for R-squared so that a positive number always means "worse".
            change = (test - train) / train * 100
            worse_by = -change if better_when == "Higher" else change
            if worse_by <= similar_limit:
                verdict = "Similar or better"
            elif worse_by <= a_little_limit:
                verdict = "A little worse"
            else:
                verdict = "Clearly worse"
            rows.append(
                {
                    "Measure": f"{name} ({scale})" if scale else name,
                    "Better when": better_when,
                    "Train": train,
                    "Test": test,
                    "Difference": test - train,
                    "Test worse than train by %": worse_by,
                    "Test compared with train": verdict,
                    "Naive baseline (test)": baseline,
                }
            )
    table = pd.DataFrame(rows).set_index("Measure")

    colours = {"Similar or better": "green", "A little worse": "darkorange", "Clearly worse": "red"}

    def verdict_colour(row: pd.Series) -> list[str]:
        return [f"color: {colours[row['Test compared with train']]}; font-weight: 600"] * len(row)

    return (
        table.style.apply(verdict_colour, axis=1)
        .format("{:.3f}", subset=["Train", "Test", "Difference", "Naive baseline (test)"])
        .format("{:+.1f}", subset=["Test worse than train by %"])
        .set_caption(
            f"Green: test is no more than {similar_limit:g}% worse than train. "
            f"Orange: {similar_limit:g}% to {a_little_limit:g}% worse. "
            f"Red: more than {a_little_limit:g}% worse."
        )
    )
