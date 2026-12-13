import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pmr_ds_utils import (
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


@pytest.fixture
def related() -> pd.DataFrame:
    """A target with a straight-line driver, a curved driver, an overlapping pair and noise."""
    rng = np.random.default_rng(1)
    x = np.linspace(1, 10, 200)
    return pd.DataFrame(
        {
            "linear": x + rng.normal(scale=0.3, size=200),
            "copy": x + rng.normal(scale=0.05, size=200),  # almost the same as linear
            "curved": np.exp(-x) + rng.normal(scale=1e-6, size=200),
            "noise": rng.normal(size=200),
            "y": x,
            "text": ["a"] * 200,
        }
    )


def test_target_correlation_table_labels(related):
    table = pmr_target_correlation_table(related, "y").data
    assert "y" not in table.index and "text" not in table.index
    assert table.loc["linear", ["strength", "shape"]].tolist() == ["Strong", "Close to linear"]
    assert table.loc["curved", "shape"] == "Curved"
    assert table.loc["noise", "strength"] == "Weak"
    assert table["correlation"].abs().is_monotonic_decreasing
    assert table.loc["linear", "explains alone %"] == pytest.approx(
        related["linear"].corr(related["y"]) ** 2 * 100
    )
    assert table.loc["curved", "rank correlation"] == pytest.approx(
        related["curved"].corr(related["y"], method="spearman")
    )


def test_target_correlation_table_log_names_and_limits(related):
    styled = pmr_target_correlation_table(
        related, "y", names={"y": "Outcome", "linear": "Driver"}, log_target=True, limits=(0.3, 2)
    )
    table = styled.data
    assert table.loc["linear", "Name"] == "Driver"
    assert table.loc["linear", "with log(Outcome)"] == pytest.approx(
        related["linear"].corr(np.log(related["y"]))
    )
    # With an unreachable "strong" limit nothing is labelled Strong.
    assert "Strong" not in table["strength"].values
    assert styled.caption.startswith("Relationship with Outcome.")
    assert "with log" not in "".join(pmr_target_correlation_table(related, "y").data.columns)


def test_strong_pairs_table_groups_and_order(related):
    styled = pmr_strong_pairs_table(related, target="y", names={"y": "Outcome"})
    table = styled.data
    groups = table.index.get_level_values("Group")
    assert list(groups.categories) == [
        "Feature overlap: very strong",
        "Feature overlap: strong",
        "Link to Outcome",
    ]
    assert ("Feature overlap: very strong", "linear (linear)", "copy (copy)") in table.index
    assert ("Link to Outcome", "linear (linear)", "Outcome (y)") in table.index
    assert not any("noise" in variable for variable in table.index.get_level_values(1))
    # Most serious group first.
    assert groups[0] == "Feature overlap: very strong"
    assert groups[-1] == "Link to Outcome"
    assert "color: red" in styled.to_html() and "color: green" in styled.to_html()
    assert styled.caption.endswith("Green: strong link to Outcome.")


def test_strong_pairs_table_without_target_or_pairs(related):
    table = pmr_strong_pairs_table(related).data
    assert set(table.index.get_level_values("Group")) <= {
        "Feature overlap: very strong",
        "Feature overlap: strong",
    }
    assert (
        table.loc[("Feature overlap: very strong", "linear", "y"), "Direction"] == "Move together"
    )
    empty = pmr_strong_pairs_table(related[["linear", "noise"]])
    assert len(empty.data) == 0
    empty.to_html()


def test_grouped_correlation_heatmap_orders_and_separates(related):
    groups = {"drivers": ["linear", "copy"], "other": ["noise"], "target": ["y"]}
    pmr_grouped_correlation_heatmap(related, groups, names={"y": "Outcome"}, title="Grouped")
    ax = plt.gcf().axes[0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "linear",
        "copy",
        "noise",
        "Outcome",
    ]
    assert ax.get_title() == "Grouped"
    # Two boundaries (after 2 and after 3 variables), drawn horizontally and vertically.
    assert sorted(line.get_ydata()[0] for line in ax.lines if len(set(line.get_ydata())) == 1) == [
        2,
        3,
    ]
    assert len(ax.lines) == 4
    plt.close("all")


def test_grouped_correlation_heatmap_accepts_lists_and_validates(related):
    pmr_grouped_correlation_heatmap(related, [["linear"], ["y"]])
    plt.close("all")
    with pytest.raises(ValueError, match="more than one group"):
        pmr_grouped_correlation_heatmap(related, [["linear"], ["linear"]])
    with pytest.raises(ValueError, match="not in df"):
        pmr_grouped_correlation_heatmap(related, [["missing"]])


@pytest.fixture
def opposing() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    x = np.linspace(0, 1, 300)
    return pd.DataFrame(
        {
            "down": -x + rng.normal(scale=0.1, size=300),
            "up": x + rng.normal(scale=0.1, size=300),
            "noise": rng.normal(size=300),
            "y": x,
            "down_2": -x + rng.normal(scale=0.1, size=300),
            "constant": 1.0,
            "text": ["a"] * 300,
        }
    )


def test_correlation_groups_split_by_sign_in_dataset_order(opposing):
    assert pmr_correlation_groups(opposing, "y") == {
        "moves_against_target": ["down", "down_2"],
        "moves_with_target": ["up", "y"],
        "standalone": ["noise", "constant"],
    }


def test_correlation_groups_standalone_limit_and_bad_target(opposing):
    # With no limit, noise is placed by the sign of its (tiny) correlation with the target.
    groups = pmr_correlation_groups(opposing, "y", standalone_below=0)
    assert groups["standalone"] == ["constant"]
    assert "noise" in groups["moves_against_target"] + groups["moves_with_target"]
    with pytest.raises(ValueError, match="not a numeric column"):
        pmr_correlation_groups(opposing, "text")


def test_grouped_correlation_heatmap_calculates_groups_from_target(opposing):
    pmr_grouped_correlation_heatmap(opposing.drop(columns="constant"), target="y")
    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["down", "down_2", "up", "y", "noise"]
    assert len(ax.lines) == 4
    plt.close("all")
    with pytest.raises(ValueError, match="either groups or target"):
        pmr_grouped_correlation_heatmap(opposing)


@pytest.fixture
def outlier_data() -> pd.DataFrame:
    """100 rows; the body of each column is 1..90 spread evenly (Q1 about 25, Q3 about 75)."""
    body = list(np.linspace(1, 90, 90))
    return pd.DataFrame(
        {
            "clean": np.linspace(1, 100, 100),
            "mild": body + [160.0] * 10,  # beyond 1.5 x IQR, inside 3 x IQR
            "capped": body + [500.0] * 10,  # ten extreme values, all identical
            "segment": body + list(np.linspace(400, 600, 10)),  # extreme, all in one segment
            "lonely": body[:-1] + [45.0] * 10 + [900.0],  # a single extreme value
            "scattered": body + list(np.linspace(400, 600, 10)),  # extreme, no explanation
            "mostly_zero": [0.0] * 80 + list(np.linspace(10, 30, 20)),
            "negative": [-5.0] + list(np.linspace(1, 99, 99)),
            "flag": [0] * 95 + [1] * 5,
        }
    )


def test_outlier_flags_sides():
    series = pd.Series([-100.0, *np.linspace(1, 98, 98), 500.0])
    low, high = pmr_outlier_flags(series)
    assert low.sum() == 1 and low.iloc[0]
    assert high.sum() == 1 and high.iloc[-1]
    # A wider fence flags nothing on a symmetric column without extremes.
    assert sum(flags.sum() for flags in pmr_outlier_flags(pd.Series(np.arange(100.0)), 3)) == 0


def test_outlier_table_outcomes(outlier_data):
    in_segment = pd.Series([False] * 90 + [True] * 10)
    styled = pmr_outlier_table(
        outlier_data.drop(columns="scattered"),
        valid_ranges={"negative": (0, np.inf), "clean": (0, 100)},
        segments={"special rows": in_segment},
    )
    table = styled.data
    assert "flag" not in table.index  # binary columns are skipped by default
    assert table["Outcome"].to_dict() == {
        "clean": "No outliers",
        "mild": "Mild only: keep",
        "capped": "Extreme, explained: keep",
        "segment": "Extreme, explained: keep",
        "lonely": "Extreme, unexplained: check influence",
        "mostly_zero": "Extreme, explained: keep",
        "negative": "Invalid values: correct or remove",
    }
    explains = table["What explains the extreme ones"]
    assert explains["clean"] == "-"
    # Both capped and segment sit in the segment rows; the segment is checked first.
    assert explains["segment"] == "All are special rows"
    assert explains["lonely"] == "None: too few rows to be a pattern"
    assert explains["mostly_zero"] == "80% of rows share one value, so the IQR is very narrow"
    assert table.loc["negative", "All values valid"] == "No"
    assert table.loc["mild", ["Outliers", "Low side", "High side", "Extreme"]].tolist() == [
        10,
        0,
        10,
        0,
    ]
    assert table.loc["mild", "% of rows"] == pytest.approx(10)
    assert table.loc["mild", "x normal"] == pytest.approx(10 / 0.7)
    html = styled.to_html()
    assert all(f"color: {colour}" in html for colour in ("green", "darkorange", "red"))


def test_outlier_table_cap_unexplained_and_options(outlier_data):
    styled = pmr_outlier_table(
        outlier_data,
        columns=["capped", "scattered", "lonely"],
        names={"capped": "Capped"},
        min_pattern=1,
        row_label="towns",
    )
    table = styled.data
    assert list(table.index) == ["capped", "scattered", "lonely"]
    assert table.index.name == "Column"
    assert table.loc["capped", "Name"] == "Capped" and table.loc["lonely", "Name"] == "lonely"
    assert "% of towns" in table.columns
    assert (
        table.loc["capped", "What explains the extreme ones"]
        == "All sit at one value (500), the cap"
    )
    assert table.loc["scattered", "What explains the extreme ones"] == "None found"
    assert table.loc["scattered", "Outcome"] == "Extreme, unexplained: check influence"
    # With min_pattern=1 a single extreme value is allowed to count as a pattern (here, a cap).
    assert table.loc["lonely", "Outcome"] == "Extreme, explained: keep"
