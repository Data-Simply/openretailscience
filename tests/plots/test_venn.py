"""Tests for the plots.venn module."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.axes import Axes

from openretailscience.options import get_option, option_context
from openretailscience.plots import venn


@pytest.fixture(autouse=True)
def cleanup_figures():
    """Clean up matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def sample_venn_dataframe():
    """A sample DataFrame for Venn diagram testing."""
    return pd.DataFrame(
        {
            "group_1": [1, 0, 1],
            "group_2": [0, 1, 1],
            "group_labels": ["Online", "In store", "Online, In store"],
            "members_share": [0.45, 0.35, 0.20],
        },
    )


@pytest.mark.parametrize(
    ("df", "labels"),
    [
        (
            pd.DataFrame({"group_1": [1, 0, 1], "group_2": [0, 1, 1], "members_share": [0.4, 0.3, 0.3]}),
            ["Set A", "Set B"],
        ),
        (
            pd.DataFrame(
                {
                    "group_1": [1, 0, 0, 1, 1, 0, 1],
                    "group_2": [0, 1, 0, 1, 0, 1, 1],
                    "group_3": [0, 0, 1, 0, 1, 1, 1],
                    "members_share": [0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
                },
            ),
            ["Set A", "Set B", "Set C"],
        ),
    ],
    ids=["two_set", "three_set"],
)
def test_plot_renders_each_set_label(df, labels):
    """Venn rendering produces one set-label text per requested set."""
    result_ax = venn.plot(df=df, labels=labels, value_col="members_share", title="Test Venn Diagram")
    rendered_set_labels = [t.get_text() for t in result_ax.texts if t.get_text() in set(labels)]
    assert sorted(rendered_set_labels) == sorted(labels)


@pytest.mark.parametrize(
    ("df", "labels", "match"),
    [
        pytest.param(
            pd.DataFrame({"group_1": [1], "members_share": [1.0]}),
            ["Online"],
            "Only 2-set or 3-set Venn diagrams are supported",
            id="one_set",
        ),
        pytest.param(
            pd.DataFrame(
                {
                    "group_1": [1, 0, 0, 1, 1, 0, 1],
                    "group_2": [0, 1, 0, 1, 0, 1, 1],
                    "group_3": [0, 0, 1, 0, 1, 1, 1],
                    "members_share": [0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
                },
            ),
            ["Online", "In store"],
            "one row per region",
            id="flags_beyond_the_labels",
        ),
        pytest.param(
            pd.DataFrame({"group_1": [1, 0, 1], "group_2": [0, 1, 1], "members_share": [0.45, 0.35, 0.2]}),
            ["Online", "In store", "Click and collect"],
            "group_3",
            id="missing_flag_column",
        ),
    ],
)
def test_invalid_input_raises(df, labels, match):
    """An unsupported set count, two rows for one region, or a missing flag column raises."""
    with pytest.raises(ValueError, match=match):
        venn.plot(df=df, labels=labels, value_col="members_share")


def test_plot_adds_source_text(sample_venn_dataframe):
    """The Venn diagram renders source_text as a figure-level text element."""
    source_text = "Source: Test Data"
    result_ax = venn.plot(
        df=sample_venn_dataframe,
        labels=["Set A", "Set B"],
        value_col="members_share",
        title="Test Venn Diagram with Source",
        source_text=source_text,
    )
    rendered = [t.get_text() for t in result_ax.figure.texts]
    assert source_text in rendered


def test_subset_labels_use_data_label_size(sample_venn_dataframe):
    """Venn subset labels (numbers inside circles) are data values; size must track data_label_size."""
    custom_data_label_size = 17.0
    set_labels = ["Set A", "Set B"]
    with option_context("plot.font.data_label_size", custom_data_label_size):
        result_ax = venn.plot(df=sample_venn_dataframe, labels=set_labels, value_col="members_share")

    subset_label_texts = [t for t in result_ax.texts if t.get_text() and t.get_text() not in set_labels]
    assert len(subset_label_texts) == len(sample_venn_dataframe)
    for text in subset_label_texts:
        assert text.get_fontsize() == custom_data_label_size


def test_set_labels_use_legend_size(sample_venn_dataframe):
    """Venn set labels (Set A / Set B) functionally identify series, so they should track legend_size."""
    set_labels = ["Set A", "Set B"]
    result_ax = venn.plot(df=sample_venn_dataframe, labels=set_labels, value_col="members_share")

    set_label_texts = [t for t in result_ax.texts if t.get_text() in set_labels]
    assert len(set_label_texts) == len(set_labels)
    expected_size = get_option("plot.font.legend_size")
    for text in set_label_texts:
        assert text.get_fontsize() == expected_size


def test_venn_with_title(sample_venn_dataframe):
    """Test Venn diagram with a title to cover ax.set_title."""
    title = "Test Venn Diagram"
    result_ax = venn.plot(
        df=sample_venn_dataframe, labels=["Online", "In store"], value_col="members_share", title=title
    )

    assert isinstance(result_ax, Axes)
    title_texts = [t for t in result_ax.figure.texts if t.get_text() == title]
    assert len(title_texts) == 1


@pytest.mark.parametrize(
    ("extra_regions", "vary_size"),
    [
        pytest.param([], False, id="regions_with_members"),
        pytest.param([{"group_1": 0, "group_2": 0, "group_labels": "", "members_share": 0.15}], False, id="neither"),
        pytest.param(
            [{"group_1": 0, "group_2": 0, "group_labels": "", "members_share": 0.15}],
            True,
            id="neither_vary_size",
        ),
    ],
)
def test_subset_labels_show_value_col_of_regions_in_a_group(sample_venn_dataframe, extra_regions, vary_size):
    """Each region is labelled with its value_col value; a row with every flag 0 is not drawn."""
    set_labels = ["Online", "In store"]
    result_ax = venn.plot(
        df=pd.concat([sample_venn_dataframe, *[pd.DataFrame([row]) for row in extra_regions]], ignore_index=True),
        labels=set_labels,
        value_col="members_share",
        vary_size=vary_size,
        subset_label_formatter=lambda share: f"{share:.0%}",
    )

    subset_labels = sorted(t.get_text() for t in result_ax.texts if t.get_text() and t.get_text() not in set_labels)
    assert subset_labels == ["20%", "35%", "45%"]
