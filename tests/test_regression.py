import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.outliers_influence import variance_inflation_factor

from pmr_ds_utils import (
    pmr_mae,
    pmr_mape,
    pmr_model_performance,
    pmr_r2,
    pmr_rmse,
    pmr_vif_table,
)


@pytest.fixture
def features() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    return pd.DataFrame(
        {
            "const": 1.0,
            "a": a,
            "b": a + rng.normal(scale=0.05, size=200),  # almost a copy of a
            "c": rng.normal(size=200),  # unrelated
        }
    )


def test_vif_table_matches_statsmodels(features):
    table = pmr_vif_table(features).data
    assert "const" not in table.index
    for column in ("a", "b", "c"):
        expected = variance_inflation_factor(features.values, features.columns.get_loc(column))
        assert table.loc[column, "VIF"] == pytest.approx(expected)
    assert table["VIF"].is_monotonic_decreasing


def test_vif_table_status_and_explained_share(features):
    table = pmr_vif_table(features).data
    assert table["Status"].to_dict() == {"a": "Very high", "b": "Very high", "c": "Acceptable"}
    assert table.loc["a", "Explained by other features %"] == pytest.approx(
        (1 - 1 / table.loc["a", "VIF"]) * 100
    )
    assert table.loc["a", "Most closely related to"].startswith("b (+1.00)")


def test_vif_table_adds_constant_when_missing(features):
    with_const = pmr_vif_table(features).data
    without_const = pmr_vif_table(features.drop(columns="const")).data
    pd.testing.assert_series_equal(with_const["VIF"], without_const["VIF"], rtol=1e-8)


def test_vif_table_names_and_limits(features):
    styled = pmr_vif_table(features, names={"a": "Alpha", "b": "Beta"}, limits=(2, 1e9))
    assert styled.data.loc["a", "Name"] == "Alpha"
    assert styled.data.loc["c", "Name"] == "c"
    assert styled.data.loc["a", "Most closely related to"].startswith("Beta (+1.00)")
    assert styled.data.loc["a", "Status"] == "High"
    assert "color: darkorange" in styled.to_html()


def test_metrics_against_hand_calculated_values():
    actual = np.array([10.0, 20.0, 30.0, 40.0])
    predicted = np.array([12.0, 18.0, 33.0, 37.0])
    # Errors are -2, 2, -3, 3: squares 4, 4, 9, 9 sum to 26.
    assert pmr_rmse(actual, predicted) == pytest.approx(np.sqrt(26 / 4))
    assert pmr_mae(actual, predicted) == pytest.approx(2.5)
    assert pmr_mape(actual, predicted) == pytest.approx((0.2 + 0.1 + 0.1 + 0.075) / 4 * 100)
    # Total variation around the mean of 25 is 225 + 25 + 25 + 225 = 500.
    assert pmr_r2(actual, predicted) == pytest.approx(1 - 26 / 500)


def test_metrics_accept_pandas_series():
    actual = pd.Series([1.0, 2.0, 3.0])
    assert pmr_r2(actual, actual) == 1
    assert pmr_rmse(actual, actual) == 0
    # Predicting the mean everywhere explains nothing.
    assert pmr_r2(actual, pd.Series([2.0, 2.0, 2.0])) == 0


class FixedModel:
    """Stands in for a fitted model: predicts the first feature column plus an offset."""

    def __init__(self, offset: float = 0.0):
        self.offset = offset

    def predict(self, X):
        return np.asarray(X)[:, 0] + self.offset


@pytest.fixture
def split():
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_test = np.array([1.5, 2.5, 3.5, 4.5])
    # Train predictions are off by 0.1 and test predictions by 0.2.
    X_train = (y_train + np.array([0.1, -0.1, 0.1, -0.1, 0.1])).reshape(-1, 1)
    X_test = (y_test + np.array([0.2, -0.2, 0.2, -0.2])).reshape(-1, 1)
    return X_train, X_test, y_train, y_test


def test_model_performance_values_and_verdicts(split):
    X_train, X_test, y_train, y_test = split
    table = pmr_model_performance(FixedModel(), X_train, X_test, y_train, y_test).data
    assert list(table.index) == ["R-squared", "RMSE", "MAE", "MAPE %"]
    assert table.loc["MAE", ["Train", "Test"]].tolist() == pytest.approx([0.1, 0.2])
    assert table.loc["MAE", "Difference"] == pytest.approx(0.1)
    # The test error is double the training error: 100% worse.
    assert table.loc["MAE", "Test worse than train by %"] == pytest.approx(100)
    assert table.loc["MAE", "Test compared with train"] == "Clearly worse"
    # R-squared falls slightly; the sign is flipped so that worse is positive.
    assert 0 < table.loc["R-squared", "Test worse than train by %"] < 5
    assert table.loc["R-squared", "Test compared with train"] == "Similar or better"
    # Baseline: always predict the training median (3.0).
    assert table.loc["MAE", "Naive baseline (test)"] == pytest.approx(np.mean(np.abs(y_test - 3.0)))
    assert table.loc["R-squared", "Better when"] == "Higher"


def test_model_performance_scales_and_limits(split):
    X_train, X_test, y_train, y_test = split
    styled = pmr_model_performance(
        FixedModel(),
        X_train,
        X_test,
        y_train,
        y_test,
        scales={"log": None, "raw": np.exp},
        limits=(150, 200),
    )
    table = styled.data
    assert list(table.index[:2]) == ["R-squared (log)", "RMSE (log)"]
    assert table.loc["MAE (raw)", "Test"] == pytest.approx(
        pmr_mae(np.exp(y_test), np.exp(FixedModel().predict(X_test)))
    )
    assert table.loc["MAE (raw)", "Naive baseline (test)"] == pytest.approx(
        np.mean(np.abs(np.exp(y_test) - np.median(np.exp(y_train))))
    )
    assert table.loc["MAE (log)", "Test compared with train"] == "Similar or better"
    assert "150% to 200%" in styled.caption
    assert "color: green" in styled.to_html()
