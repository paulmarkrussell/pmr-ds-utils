import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.outliers_influence import variance_inflation_factor

from pmr_ds_utils import pmr_mae, pmr_mape, pmr_r2, pmr_rmse, pmr_vif_table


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
