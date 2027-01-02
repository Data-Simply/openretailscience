"""Tests for the customer_decision_hierarchy module."""

from unittest.mock import Mock

import ibis
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from openretailscience.analysis import customer_decision_hierarchy
from openretailscience.analysis.customer_decision_hierarchy import CustomerDecisionHierarchy
from openretailscience.options import ColumnHelper, option_context

cols = ColumnHelper()

POWDERS = ["Tide Powder", "Surf Powder", "Cheer Powder", "Gain Powder", "Oxydol Powder"]
LIQUIDS = ["Tide Liquid", "Wisk Liquid", "Era Liquid", "All Liquid", "Surf Liquid"]
FORMAT = pd.Series({**dict.fromkeys(POWDERS, "Powder"), **dict.fromkeys(LIQUIDS, "Liquid")})


@pytest.fixture(autouse=True)
def cleanup_figures():
    """Clean up matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def detergent_trips() -> pd.DataFrame:
    """Five shoppers; the first buys Tide with Wisk once, then Surf, then Tide on its own."""
    return pd.DataFrame(
        [
            (101, 9001, "Tide"),
            (101, 9001, "Wisk"),
            (101, 9002, "Surf"),
            (101, 9003, "Tide"),
            (102, 9004, "Tide"),
            (102, 9005, "Wisk"),
            (103, 9006, "Surf"),
            (103, 9007, "Surf"),
            (104, 9008, "Tide"),
            (105, 9009, "Wisk"),
        ],
        columns=[cols.customer_id, cols.transaction_id, "product"],
    )


@pytest.fixture
def format_loyal_trips() -> pd.DataFrame:
    """Shoppers who buy one product a trip and mostly stay with powder or with liquid."""
    rng = np.random.default_rng(11)
    n_customers, own_format, other_format = 3_000, 0.45, 0.05
    prefers_powder = rng.random(n_customers) < 0.5  # noqa: PLR2004 (half of the shoppers)
    is_powder = (FORMAT == "Powder").to_numpy()
    bought = rng.random((n_customers, len(FORMAT))) < np.where(
        prefers_powder[:, None] == is_powder[None, :], own_format, other_format
    )
    customer, product = np.nonzero(bought)
    return pd.DataFrame(
        {
            cols.customer_id: 1_000 + customer,
            cols.transaction_id: 50_000 + np.arange(customer.size),
            "product": FORMAT.index.to_numpy()[product],
        }
    )


@pytest.fixture
def popularity_only_chance() -> np.ndarray:
    """Chance that each of 4,000 shoppers (rows) buys each of 40 products, from popularity alone."""
    rng = np.random.default_rng(3)
    popularity = rng.lognormal(0, 1, 40)
    amount_bought = rng.gamma(1.0, 1.0, 4_000)
    return 1 - np.exp(-np.outer(amount_bought, 2.5 * popularity / popularity.sum()))


class TestSubstitutes:
    """Tests for CustomerDecisionHierarchy.substitutes."""

    @pytest.mark.parametrize(
        ("exclude_same_transaction_products", "tide_wisk_co_buyers", "tide_wisk_distance"),
        [
            # Tide-Wisk: a=1 (shopper 102), b=1 (Tide only), c=1 (Wisk only), d=1 (neither): Q = 0
            pytest.param(True, 1, 0.5, id="excluded"),
            # Shopper 101 counts too, so a=2: Q = (2*1 - 1*1) / (2*1 + 1*1) = 1/3
            pytest.param(False, 2, 1 / 3, id="kept"),
        ],
    )
    def test_same_basket_drops_only_that_pair(
        self, detergent_trips, exclude_same_transaction_products, tide_wisk_co_buyers, tide_wisk_distance
    ):
        """Buying Tide with Wisk drops the shopper from that pair only; both still pair with Surf."""
        result = CustomerDecisionHierarchy(
            detergent_trips,
            product_col="product",
            exclude_same_transaction_products=exclude_same_transaction_products,
            min_buyers=1,
        ).substitutes

        # Surf with either: a=1, b=1, c=2, d=1, so Q = (1*1 - 1*2) / (1*1 + 1*2) = -1/3 and distance = 2/3
        expected = pd.DataFrame(
            [
                ("Surf", "Tide", 2, 3, 2 / 3, 1),
                ("Surf", "Wisk", 2, 3, 2 / 3, 1),
                ("Tide", "Wisk", 3, 3, tide_wisk_distance, tide_wisk_co_buyers),
                ("Tide", "Surf", 3, 2, 2 / 3, 1),
                ("Wisk", "Tide", 3, 3, tide_wisk_distance, tide_wisk_co_buyers),
                ("Wisk", "Surf", 3, 2, 2 / 3, 1),
            ],
            columns=["product_1", "product_2", "buyers_1", "buyers_2", "distance", "co_buyers"],
        )
        pd.testing.assert_frame_equal(result.drop(columns="expected_co_buyers"), expected)

    def test_pair_only_ever_bought_together_has_no_association(self, detergent_trips):
        """With every shared buyer left out there is nothing to measure, so the distance is 0.5 and not NaN."""
        softener = pd.DataFrame(
            {cols.customer_id: [104, 104], cols.transaction_id: [9008, 9010], "product": ["Downy", "Downy"]}
        )

        result = CustomerDecisionHierarchy(
            pd.concat([detergent_trips, softener]), product_col="product", min_buyers=1
        ).substitutes.set_index(["product_1", "product_2"])

        assert result.loc[("Downy", "Tide"), ["co_buyers", "distance"]].tolist() == [0, 0.5]

    def test_expected_co_buyers_keep_each_products_total(self, format_loyal_trips):
        """Popularity alone moves co-buyers between pairs, and leaves each product's total as it was."""
        pairs = CustomerDecisionHierarchy(format_loyal_trips, product_col="product").substitutes

        totals = pairs.groupby("product_1")[["co_buyers", "expected_co_buyers"]].sum()

        np.testing.assert_allclose(totals["expected_co_buyers"], totals["co_buyers"], rtol=1e-6)


class TestGroups:
    """Tests for the groups in CustomerDecisionHierarchy.df."""

    def test_groups_follow_what_shoppers_stay_loyal_to(self, format_loyal_trips):
        """Shoppers who stay within a format give one group per format, split at the first level."""
        result = CustomerDecisionHierarchy(format_loyal_trips, product_col="product").df

        assert result.columns.tolist() == ["product", "buyers", "group", "group_level_1"]
        assert result.groupby("group")["product"].agg(set).tolist() in (
            [set(POWDERS), set(LIQUIDS)],
            [set(LIQUIDS), set(POWDERS)],
        )
        assert result["group"].tolist() == result["group_level_1"].tolist()

    def test_deeper_levels_nest_and_end_at_group(self):
        """Loyalty to a brand within a format gives a second level, each group inside one first-level group."""
        rng = np.random.default_rng(5)
        n_customers = 20_000
        product_format, product_brand = np.repeat([0, 1], 10), np.repeat([0, 1, 2, 3], 5)
        home_brand = rng.integers(0, 4, n_customers)
        chance = np.select(
            [home_brand[:, None] == product_brand, home_brand[:, None] // 2 == product_format], [0.5, 0.15], 0.02
        )
        customer, product = np.nonzero(rng.random(chance.shape) < chance)
        trips = pd.DataFrame(
            {cols.customer_id: customer, cols.transaction_id: np.arange(customer.size), "product": product}
        )

        result = CustomerDecisionHierarchy(trips, product_col="product").df.sort_values("product")

        assert pd.crosstab(result["group_level_1"], product_format).gt(0).sum(axis=1).tolist() == [1, 1]
        assert pd.crosstab(result["group_level_2"], product_brand).gt(0).sum(axis=1).tolist() == [1, 1, 1, 1]
        assert result["group"].tolist() == result["group_level_2"].tolist()

    def test_no_groups_when_only_popularity_differs(self, popularity_only_chance):
        """Shoppers who differ only in how much they buy leave every product in one group."""
        rng = np.random.default_rng(3)
        n_customers = 100_000
        shoppers = popularity_only_chance[rng.integers(0, len(popularity_only_chance), n_customers)]
        customer, product = np.nonzero(rng.random(shoppers.shape) < shoppers)
        trips = pd.DataFrame(
            {cols.customer_id: customer, cols.transaction_id: np.arange(customer.size), "product": product}
        )

        result = CustomerDecisionHierarchy(trips, product_col="product").df

        assert result["group"].tolist() == [1] * popularity_only_chance.shape[1]
        assert result["group_level_1"].tolist() == [1] * popularity_only_chance.shape[1]

    def test_no_groups_at_fifty_million_customers(self, popularity_only_chance):
        """At 50 million shoppers a trivial departure from popularity is significant, but isn't a group."""
        both = popularity_only_chance.T @ popularity_only_chance / len(popularity_only_chance) * 50_000_000
        co_buyers = np.triu(np.random.default_rng(3).poisson(both), k=1)

        assert not CustomerDecisionHierarchy._has_groups(co_buyers + co_buyers.T)

    def test_shoppers_who_buy_a_brands_whole_range_group_by_brand(self):
        """A branch whose co-buyers fit popularity exactly is one group; its near-zero chi-square mustn't overflow."""
        shades = np.array([f"{brand} Shade {n:02d}" for brand in ("Essie", "OPI") for n in range(30)])
        n_customers = 100
        customer, shade = np.divmod(np.arange(n_customers * 30), 30)
        trips = pd.DataFrame(
            {
                cols.customer_id: customer,
                cols.transaction_id: np.arange(customer.size),
                "product": shades[shade + 30 * (customer % 2)],
            }
        )

        result = CustomerDecisionHierarchy(trips, product_col="product").df

        assert result.groupby("group")["product"].agg(set).tolist() == [set(shades[:30]), set(shades[30:])]

    def test_products_with_no_co_buyers_do_not_hide_the_groups(self, format_loyal_trips):
        """Products whose buyers never buy anything else say nothing about the others, so the formats still split."""
        trips = format_loyal_trips[format_loyal_trips[cols.customer_id] < 1_300]  # noqa: PLR2004 (300 shoppers)
        n_samples, buyers_each = 20, 50
        samples = pd.DataFrame(
            {
                cols.customer_id: 10_000 + np.arange(n_samples * buyers_each),
                cols.transaction_id: 100_000 + np.arange(n_samples * buyers_each),
                "product": np.repeat([f"Trial Sachet {n:02d}" for n in range(n_samples)], buyers_each),
            }
        )

        result = CustomerDecisionHierarchy(pd.concat([trips, samples]), product_col="product").df

        groups = result.groupby("group")["product"].agg(set).tolist()
        assert set(POWDERS) in groups
        assert set(LIQUIDS) in groups

    def test_product_below_min_buyers_has_no_group_but_keeps_its_substitutes(self, format_loyal_trips):
        """A new line with too few buyers to place is left out of the groups, not out of the results."""
        existing_buyers = format_loyal_trips[cols.customer_id].unique()[:20]
        launch = pd.DataFrame(
            {cols.customer_id: existing_buyers, cols.transaction_id: np.arange(20), "product": "Persil Liquid"}
        )

        cdh = CustomerDecisionHierarchy(pd.concat([format_loyal_trips, launch]), product_col="product", min_buyers=21)

        assert cdh.df.loc[cdh.df["group"].isna(), "product"].tolist() == ["Persil Liquid"]
        assert (cdh.substitutes["product_1"] == "Persil Liquid").sum() == len(FORMAT)


class TestPartitionStrength:
    """Tests for CustomerDecisionHierarchy.partition_strength."""

    def test_what_shoppers_stay_loyal_to_scores_above_an_unrelated_label(self, format_loyal_trips):
        """Shoppers stay within a format and cross freely between pack sizes, and the scores say so."""
        cdh = CustomerDecisionHierarchy(format_loyal_trips, product_col="product")
        pack_size = pd.Series(["Small", "Large"] * 5, index=FORMAT.index)

        assert cdh.partition_strength(FORMAT) > 0.5  # noqa: PLR2004 (most of the way to never crossing)
        assert cdh.partition_strength(pack_size) == pytest.approx(0, abs=0.12)

    def test_never_crossing_scores_one(self):
        """Shoppers who only ever buy within a label's value score exactly 1."""
        baskets = [("Tide Powder", "Surf Powder"), ("Wisk Liquid", "Era Liquid")] * 3
        trips = pd.DataFrame(
            [
                (customer, 10 * customer + n, name)
                for customer, names in enumerate(baskets)
                for n, name in enumerate(names)
            ],
            columns=[cols.customer_id, cols.transaction_id, "product"],
        )

        cdh = CustomerDecisionHierarchy(trips, product_col="product", min_buyers=1)

        assert cdh.partition_strength(FORMAT) == pytest.approx(1)

    @pytest.mark.parametrize(
        ("label", "error", "match"),
        [
            pytest.param(FORMAT.drop("Era Liquid"), ValueError, r"no value for \['Era Liquid'\]", id="missing_product"),
            pytest.param(pd.Series("Detergent", index=FORMAT.index), ValueError, "at least two", id="one_value"),
            pytest.param(
                pd.concat([FORMAT, FORMAT.head(1)]),
                ValueError,
                r"more than once: \['Tide Powder'\]",
                id="repeated_product",
            ),
            pytest.param(FORMAT.to_dict(), TypeError, "pandas Series", id="not_a_series"),
        ],
    )
    def test_rejects_label_it_cannot_score(self, format_loyal_trips, label, error, match):
        """A label that skips a product or never varies raises, naming the problem."""
        cdh = CustomerDecisionHierarchy(format_loyal_trips, product_col="product")
        with pytest.raises(error, match=match):
            cdh.partition_strength(label)


class TestInput:
    """Tests for the data CustomerDecisionHierarchy accepts."""

    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(ibis.memtable, id="ibis_table"),
            pytest.param(lambda df: df.astype({cols.customer_id: "category", "product": "category"}), id="categorical"),
            pytest.param(lambda df: pd.concat([df, df]), id="repeated_lines"),
            pytest.param(
                lambda df: pd.concat([df, df.assign(**{cols.customer_id: None})]).astype({cols.customer_id: "Int64"}),
                id="null_customers",
            ),
            pytest.param(lambda df: pd.concat([df, df.assign(product=None)]), id="null_products"),
            pytest.param(lambda df: df.assign(supplier_code=[1001, "A17"] * 5), id="mixed_type_unused_column"),
        ],
    )
    def test_same_purchases_give_same_result(self, detergent_trips, convert):
        """How the purchases arrive, and lines with no customer or product, don't change the counts."""
        expected = CustomerDecisionHierarchy(detergent_trips, product_col="product", min_buyers=1)

        result = CustomerDecisionHierarchy(convert(detergent_trips), product_col="product", min_buyers=1)

        pd.testing.assert_frame_equal(result.substitutes, expected.substitutes)
        pd.testing.assert_frame_equal(result.df, expected.df)

    @pytest.mark.parametrize("exclude_same_transaction_products", [True, False])
    def test_guests_are_left_out(self, guest_sales, exclude_same_transaction_products):
        """Guest sales aren't one customer who bought everything, which would make every product a substitute."""
        result, expected = (
            CustomerDecisionHierarchy(
                df,
                product_col="product_name",
                exclude_same_transaction_products=exclude_same_transaction_products,
                min_buyers=1,
            ).substitutes
            for df in guest_sales
        )

        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize(("customer_ids", "unknown_customer_value"), [(["C1001", "-1"], -1), ([1001, -1], "-1")])
    def test_unknown_customer_value_of_another_type_raises(self, customer_ids, unknown_customer_value):
        """A guest ID that can't match the column is an error, not a guest kept as a customer."""
        df = pd.DataFrame(
            {cols.customer_id: customer_ids, cols.transaction_id: [1, 2], "product_name": ["Milk", "Bread"]}
        )

        with (
            option_context("data.unknown_customer_value", unknown_customer_value),
            pytest.raises(TypeError, match=r"^data\.unknown_customer_value .* can't be compared with column"),
        ):
            CustomerDecisionHierarchy(df, product_col="product_name")

    def test_uses_configured_column_names(self, detergent_trips):
        """Customer and transaction columns are found under the names set in the options."""
        expected = CustomerDecisionHierarchy(detergent_trips, product_col="product", min_buyers=1).substitutes
        renamed = detergent_trips.rename(columns={cols.customer_id: "card_no", cols.transaction_id: "receipt_no"})

        with option_context("column.customer_id", "card_no", "column.transaction_id", "receipt_no"):
            result = CustomerDecisionHierarchy(renamed, product_col="product", min_buyers=1).substitutes

        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            pytest.param({"product_col": "sku"}, ValueError, "sku", id="missing_column"),
            pytest.param({"method": "jaccard"}, ValueError, r"\['yules_q'\]. Got 'jaccard'", id="unknown_method"),
            pytest.param({"min_buyers": 0}, ValueError, "min_buyers must be at least 1. Got 0", id="min_buyers_zero"),
            pytest.param({"min_buyers": 2.5}, TypeError, "min_buyers", id="min_buyers_fraction"),
            pytest.param(
                {"min_buyers": 4}, ValueError, "Only 0 of 3 products have at least 4 buyers", id="too_few_products"
            ),
        ],
    )
    def test_rejects_invalid_arguments(self, detergent_trips, kwargs, error, match):
        """Arguments that can't be used raise an error naming the argument and its value."""
        with pytest.raises(error, match=match):
            CustomerDecisionHierarchy(detergent_trips, **{"product_col": "product", **kwargs})

    def test_rejects_positional_min_buyers(self, detergent_trips):
        """A seed passed by position, where random_state used to be, raises instead of becoming min_buyers."""
        with pytest.raises(TypeError, match="positional arguments"):
            CustomerDecisionHierarchy(detergent_trips, "product", True, "yules_q", 2)

    def test_missing_column_error_lists_every_column_in_the_data(self, detergent_trips):
        """The error shows the product column's real name, not only the columns the analysis found."""
        trips = detergent_trips.rename(columns={"product": "product_name"})
        with pytest.raises(ValueError, match=r"missing required columns: \['sku'\].*'product_name'\]"):
            CustomerDecisionHierarchy(trips, product_col="sku")

    @pytest.mark.parametrize("product_col", ["buyers", "group", "group_level_1"])
    def test_rejects_product_column_named_like_a_result(self, detergent_trips, product_col):
        """A product column that would clash with a result column raises instead of losing the product names."""
        trips = detergent_trips.rename(columns={"product": product_col})
        with pytest.raises(ValueError, match=f"product_col can't be '{product_col}'"):
            CustomerDecisionHierarchy(trips, product_col=product_col, min_buyers=1)

    def test_rejects_spellings_the_database_treats_as_one_product(self, format_loyal_trips):
        """A case-insensitive column can come back as "Tide Powder" in one query and "TIDE POWDER" in the next."""
        product = format_loyal_trips["product"]
        even_trip = format_loyal_trips[cols.transaction_id] % 2 == 0
        trips = format_loyal_trips.assign(product=product.where(even_trip, product.str.upper()))
        connection = ibis.duckdb.connect()
        connection.create_table("trips", trips)
        connection.raw_sql("ALTER TABLE trips ALTER product TYPE VARCHAR COLLATE NOCASE")
        with pytest.raises(ValueError, match="differ between queries"):
            CustomerDecisionHierarchy(connection.table("trips"), product_col="product")

    def test_rejects_lines_that_change_between_queries(self, detergent_trips, monkeypatch):
        """Shoppers loaded after the buyers are counted would give more co-buyers than buyers, and distances above 1."""
        connection = ibis.duckdb.connect()
        trips = connection.create_table("trips", detergent_trips)
        loaded = pd.concat(
            detergent_trips.assign(**{cols.customer_id: detergent_trips[cols.customer_id] + 1_000 * n})
            for n in range(1, 6)
        )
        execute = connection.execute
        monkeypatch.setattr(
            connection,
            "execute",
            lambda expr, **kwargs: (execute(expr, **kwargs), connection.insert("trips", loaded))[0],
        )
        with pytest.raises(ValueError, match="rows changed between queries"):
            CustomerDecisionHierarchy(trips, product_col="product", min_buyers=1)

    def test_rejects_more_products_than_it_can_compare(self, detergent_trips, monkeypatch):
        """Too many products stops before the pair query, which is the expensive one."""
        monkeypatch.setattr(customer_decision_hierarchy, "MAX_PRODUCTS", 2)
        connection = ibis.duckdb.connect()
        trips = connection.create_table("trips", detergent_trips)
        run_query = Mock(wraps=connection.execute)
        monkeypatch.setattr(connection, "execute", run_query)

        with pytest.raises(ValueError, match="'product' has more than the 2 products"):
            CustomerDecisionHierarchy(trips, product_col="product", min_buyers=1)

        run_query.assert_called_once()

    def test_fetches_no_more_products_than_the_check_needs(self, detergent_trips, monkeypatch):
        """A column with millions of values, such as a receipt number, isn't pulled into memory to be rejected."""
        monkeypatch.setattr(customer_decision_hierarchy, "MAX_PRODUCTS", 1)
        lines = ibis.memtable(detergent_trips.set_axis(["customer", "basket", "product"], axis=1))

        buyers, _ = CustomerDecisionHierarchy._count_buyers(lines)

        assert len(buyers) == 2  # noqa: PLR2004 (one over the limit)

    def test_rejects_purchases_with_no_pair_to_compare(self, detergent_trips):
        """If nobody bought two products on separate trips there is nothing to measure."""
        one_product_each = detergent_trips.drop_duplicates(cols.customer_id)
        with pytest.raises(ValueError, match="No customer bought two different products"):
            CustomerDecisionHierarchy(one_product_each, product_col="product", min_buyers=1)


class TestPlot:
    """Tests for CustomerDecisionHierarchy.plot."""

    LONG_PRODUCT_NAMES = (
        "Premium Organic Whole Bean Coffee 1kg",
        "Single Origin Ethiopian Yirgacheffe 500g",
        "Decaffeinated Swiss Water Process Blend 250g",
        "Cold Brew Concentrate Vanilla Bean 1L",
        "Espresso Roast Italian Dark Blend 750g",
    )

    SHORT_PRODUCT_NAMES = (
        "Coke",
        "Pepsi",
        "Sprite",
        "Fanta",
        "Tonic",
    )

    @staticmethod
    def _build_cdh(product_names: tuple[str, ...]) -> CustomerDecisionHierarchy:
        """Build a CDH from eight shoppers' single-product trips."""
        purchase_pattern = [
            (1, 1, product_names[0]),
            (1, 2, product_names[1]),
            (2, 3, product_names[0]),
            (2, 4, product_names[1]),
            (3, 5, product_names[2]),
            (3, 6, product_names[3]),
            (4, 7, product_names[2]),
            (4, 8, product_names[3]),
            (5, 9, product_names[4]),
            (6, 10, product_names[4]),
            (7, 11, product_names[0]),
            (7, 12, product_names[2]),
            (8, 13, product_names[1]),
            (8, 14, product_names[3]),
        ]
        df = pd.DataFrame(
            purchase_pattern,
            columns=[cols.customer_id, cols.transaction_id, "product_name"],
        )
        return CustomerDecisionHierarchy(data=df, product_col="product_name", min_buyers=1)

    @pytest.fixture
    def long_label_cdh(self):
        """A CDH whose product names need rotating to fit."""
        return self._build_cdh(self.LONG_PRODUCT_NAMES)

    @pytest.fixture
    def short_label_cdh(self):
        """A CDH whose product names fit horizontally."""
        return self._build_cdh(self.SHORT_PRODUCT_NAMES)

    def test_chrome_layout_reserves_room_for_rotated_tick_labels(self, long_label_cdh):
        """Chrome must run after the dendrogram so its tight_layout sees the rotated x-tick labels."""
        fig, ax = plt.subplots(figsize=(10, 5))
        long_label_cdh.plot(title="Substitutability", ax=ax, orientation="top")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_y0_fig = [
            t.get_window_extent(renderer=renderer).y0 / fig.bbox.height for t in ax.get_xticklabels() if t.get_text()
        ]
        assert len(label_y0_fig) == len(self.LONG_PRODUCT_NAMES)
        assert min(label_y0_fig) >= 0.0, (
            f"rotated x-tick labels extend below the figure (min y0={min(label_y0_fig):.3f}); "
            "chrome layout must run after the dendrogram so tight_layout reserves space for them"
        )

    def test_short_labels_render_horizontally_via_auto_rotate(self, short_label_cdh):
        """Short names stay horizontal; setting a rotation before standard_graph_styles would stop it choosing one."""
        fig, ax = plt.subplots(figsize=(12, 5))
        short_label_cdh.plot(title="Substitutability", ax=ax, orientation="top")
        fig.canvas.draw()
        rotations = {t.get_rotation() for t in ax.get_xticklabels() if t.get_text()}
        assert rotations == {0.0}, (
            f"expected horizontal labels for short product names at generous figsize, got {rotations}"
        )

    def test_top_join_is_drawn_at_the_average_distance_between_its_sides(self, format_loyal_trips):
        """Powders and liquids join at the mean distance of the pairs between them, not the closest or furthest."""
        cdh = CustomerDecisionHierarchy(format_loyal_trips, product_col="product")
        pairs = cdh.substitutes
        between = pairs["product_1"].map(FORMAT) != pairs["product_2"].map(FORMAT)

        ax = cdh.plot()

        top_join = max(path.vertices[:, 1].max() for lines in ax.collections for path in lines.get_paths())
        assert top_join == pytest.approx(pairs.loc[between, "distance"].mean())
