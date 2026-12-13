import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pmr_ds_utils import pmr_concentration_table, pmr_histogram_boxplot, pmr_summary_table


@pytest.fixture
def shapes() -> pd.DataFrame:
    """Thirty rows with one column of each shape the summary table can label."""
    moderate = np.exp(np.linspace(0, 2.5, 30))  # skew about 0.9
    extreme = np.r_[np.arange(1.0, 30.0), 1000.0]  # one huge value, skew about 5.5
    return pd.DataFrame(
        {
            "sym": np.arange(1.0, 31.0),
            "right": moderate,
            "left": -moderate,
            "high_right": extreme,
            "high_left": -extreme,
            "flag": [0] * 28 + [1] * 2,
            "text": ["a"] * 30,
        }
    )


def test_summary_table_labels_each_shape(shapes):
    table = pmr_summary_table(shapes).data
    assert table["shape"].to_dict() == {
        "sym": "Roughly symmetric",
        "right": "Right-skewed",
        "left": "Left-skewed",
        "high_right": "Highly right-skewed",
        "high_left": "Highly left-skewed",
        "flag": "Binary flag",
    }


def test_summary_table_keeps_describe_columns_and_adds_three(shapes):
    table = pmr_summary_table(shapes).data
    described = shapes.describe().T
    assert list(table.columns) == [*described.columns, "skew", "outliers %", "shape"]
    pd.testing.assert_frame_equal(table[described.columns], described)
    pd.testing.assert_series_equal(
        table["skew"], shapes.select_dtypes("number").skew(), check_names=False
    )


def test_summary_table_outlier_share(shapes):
    table = pmr_summary_table(shapes).data
    # One value in 30 is far outside the box-plot whiskers.
    assert table.loc["high_right", "outliers %"] == pytest.approx(100 / 30)
    assert table.loc["sym", "outliers %"] == 0


def test_summary_table_skew_limits_change_labels(shapes):
    table = pmr_summary_table(shapes, skew_limits=(0.5, 10)).data
    assert table.loc["high_right", "shape"] == "Right-skewed"
    assert "Red: above 10." in pmr_summary_table(shapes, skew_limits=(0.5, 10)).caption


def test_summary_table_names(shapes):
    table = pmr_summary_table(shapes, names={"sym": "Symmetric"}).data
    assert table.columns[0] == "Name"
    assert table.loc["sym", "Name"] == "Symmetric"
    # A column without a business name falls back to its code.
    assert table.loc["right", "Name"] == "right"


def test_summary_table_renders_and_colours_rows(shapes):
    html = pmr_summary_table(shapes).to_html()
    for colour in ("green", "darkorange", "red", "gray"):
        assert f"color: {colour}" in html


def test_summary_table_needs_numeric_columns():
    with pytest.raises(ValueError, match="no numeric columns"):
        pmr_summary_table(pd.DataFrame({"text": ["a", "b"]}))


def test_concentration_table_labels_and_shares():
    df = pd.DataFrame(
        {
            "spread": range(10),
            "concentrated": [7, 7, 7, 1, 2, 3, 4, 5, 6, 8],  # 30% on one value
            "at_limit": [7, 7, 1, 2, 3, 4, 5, 6, 8, 9],  # exactly 20%
            "high": [7] * 6 + [1, 2, 3, 4],  # 60%
            "flag": [0] * 9 + [1],
            "text": ["x"] * 6 + ["a", "b", "c", "d"],
        }
    )
    table = pmr_concentration_table(df).data
    assert table["pattern"].to_dict() == {
        "spread": "Spread out",
        "concentrated": "Concentrated",
        "at_limit": "Concentrated",
        "high": "Highly concentrated",
        "flag": "Binary flag",
        "text": "Highly concentrated",
    }
    assert table.loc["high", "most common value"] == 7
    assert table.loc["high", "% of rows"] == pytest.approx(60)
    assert table.loc["high", "distinct values"] == 5
    assert table.loc["text", "most common value"] == "x"
    # Mixed text and numbers still render.
    assert ">x<" in pmr_concentration_table(df).to_html()


def test_concentration_table_names_and_limits():
    df = pd.DataFrame({"a": [7, 7, 7, 1, 2, 3, 4, 5, 6, 8]})
    styled = pmr_concentration_table(df, names={"a": "Alpha"}, limits=(40, 50))
    assert styled.data.loc["a", "Name"] == "Alpha"
    assert styled.data.loc["a", "pattern"] == "Spread out"
    assert "40% to 50%" in styled.caption


def test_histogram_boxplot_uses_business_name(shapes):
    pmr_histogram_boxplot(shapes, "right", names={"right": "Right Tail"})
    ax_box, ax_hist = plt.gcf().axes
    assert (
        ax_box.get_title()
        == f"Distribution of Right Tail (skewness = {shapes['right'].skew():.2f})"
    )
    assert ax_hist.get_xlabel() == "Right Tail (right)"
    assert [text.get_text() for text in ax_hist.get_legend().get_texts()] == ["Mean", "Median"]
    plt.close("all")


def test_histogram_boxplot_without_names(shapes):
    pmr_histogram_boxplot(shapes, "sym")
    ax_box, ax_hist = plt.gcf().axes
    assert ax_box.get_title().startswith("Distribution of sym ")
    assert ax_hist.get_xlabel() == "sym"
    plt.close("all")
