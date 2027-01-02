"""Which products customers treat as substitutes, and the nested groups those substitutes form.

For market-basket co-occurrence rules between products, use :mod:`openretailscience.analysis.product_association`
instead.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ibis import _
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import ncx2

from openretailscience.core.validation import (
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_integer,
    ensure_value_choice,
    identified_customer_flag,
)
from openretailscience.options import ColumnHelper
from openretailscience.plots.styles.styling_helpers import standard_graph_styles

if TYPE_CHECKING:
    import ibis
    from matplotlib.axes import Axes, SubplotBase

# The product matrices are held in memory, and the database joins every pair of products a customer bought
MAX_PRODUCTS = 5_000
MIN_PRODUCTS = 2
SPLIT_SIGNIFICANCE = 0.01
# Cohen's w for a small effect. Significance alone splits everything once there are millions of customers.
MIN_SPLIT_EFFECT = 0.1
# Popularity alone always fits the co-buyers of three products exactly, so fewer than four can't be tested
MIN_TESTABLE_PRODUCTS = 4
POPULARITY_FIT_ITERATIONS = 200


class CustomerDecisionHierarchy:
    """Finds which products customers treat as substitutes, and the nested groups they form.

    Products bought by the same customers on separate trips are close substitutes. A customer who bought two
    products in the same basket is left out of that pair's counts, but still counts for each product's other pairs.
    Pass one category at a time.

    Rows with a null customer ID, or the ``data.unknown_customer_value`` ID when that option is set, are left out.

    Results, available after initialization:

    - ``df``: one row per product with its ``buyers`` and ``group``. ``group_level_1`` is the first split of the
      products and each later ``group_level_n`` splits the one before; ``group`` equals the last of them. A branch
      splits while its products' co-buyers depart from what popularity alone predicts, so a category with no
      pattern is one group. The departure is measured over the whole branch, so a handful of close substitutes
      among 70 or more other products can stay unsplit; ``substitutes`` still shows them. Groups are missing for
      products with fewer than ``min_buyers``.
    - ``substitutes``: one row per ordered pair of products, closest first within each product. ``distance`` is in
      [0, 1]: 0 = every buyer of one also buys the other, 0.5 = no association, 1 = never the same buyer, or no
      customer bought neither. ``co_buyers`` counts the customers who bought both, and ``expected_co_buyers`` is
      what popularity alone predicts. Products with fewer than ``min_buyers`` are included but their distances are
      unreliable (a single buyer who also bought a best seller puts the two at 0), so filter on ``buyers_2``
      before taking the closest. A small distance with ``co_buyers`` far below ``expected_co_buyers`` marks likely
      complements: nearly everyone bought the two in one basket, and the distance rests on the few who didn't.
    - ``partition_strength(label)``: how far shoppers stay within one brand, format, size and so on.
    - ``plot()``: dendrogram of the grouped products (average linkage).

    Examples:
        >>> from openretailscience.analysis import CustomerDecisionHierarchy
        >>> cdh = CustomerDecisionHierarchy(df=transactions, product_col="product")
        >>> closest = cdh.substitutes.query("buyers_2 >= 50").drop_duplicates("product_1")
        >>> brands = transactions.group_by("product").agg(brand=transactions.brand.max()).execute()
        >>> brand_loyalty = cdh.partition_strength(brands.set_index("product")["brand"])
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        product_col: str,
        exclude_same_transaction_products: bool = True,
        method: Literal["yules_q"] = "yules_q",
        *,
        min_buyers: int = 50,
    ) -> None:
        """Count each pair's buyers in the database, then build the distances and groups from the counts.

        Args:
            df (pd.DataFrame | ibis.Table): Transaction lines with the option-derived customer_id and transaction_id
                columns and ``product_col``. Lines with no product are left out. An Ibis table is queried more than
                once and must give the same rows each time, so call ``.cache()`` on a random sample first.
            product_col (str): Column with the product identifiers to analyze.
            exclude_same_transaction_products (bool): When True, leave a customer out of a pair's counts
                if they ever bought the two products in the same transaction.
            method (Literal["yules_q"]): Distance method.
            min_buyers (int): Fewest buyers a product needs to be placed in a group.

        Raises:
            TypeError: If ``df`` is not a pandas DataFrame or Ibis table, ``method`` is not a string,
                ``min_buyers`` is not an integer, or the ``data.unknown_customer_value`` option can't be compared with
                customer_id.
            ValueError: If the required columns are missing from the data.
            ValueError: If ``method`` is not "yules_q", ``product_col`` is "buyers", "group" or a "group_level_n", or
                ``min_buyers`` is less than 1.
            ValueError: If there are too many products to compare, fewer than two reach ``min_buyers``, or no
                customer bought two different products.
            ValueError: If the products or rows visibly change between queries, as product spellings can in a
                case-insensitive column.
        """
        cols = ColumnHelper()
        required_cols = [cols.customer_id, cols.transaction_id, product_col]
        if isinstance(df, pd.DataFrame):
            # Checked before columns are dropped, so the error lists them all
            ensure_data_has_columns(df, required_cols)
            # An unused column of mixed types can't be converted to an Ibis table
            df = df.loc[:, df.columns.isin(required_cols)]
        table = ensure_ibis_table(df)
        ensure_data_has_columns(table, required_cols)
        if product_col in ["buyers", "group"] or product_col.startswith("group_level_"):
            msg = f"product_col can't be {product_col!r}, which names a result column. Rename it first."
            raise ValueError(msg)
        method = ensure_value_choice(method, ["yules_q"], "method")
        ensure_integer(min_buyers, "min_buyers")
        if min_buyers < 1:
            msg = f"min_buyers must be at least 1. Got {min_buyers}."
            raise ValueError(msg)

        lines = table.filter(
            table[product_col].notnull(),  # noqa: PD004 (ibis API)
            identified_customer_flag(table),
        ).select(customer=_[cols.customer_id], basket=_[cols.transaction_id], product=_[product_col])

        buyers, n_customers = self._count_buyers(lines)
        if len(buyers) > MAX_PRODUCTS:
            msg = (
                f"{product_col!r} has more than the {MAX_PRODUCTS} products that can be compared. "
                "Filter the rows to one category first."
            )
            raise ValueError(msg)
        self._grouped = np.flatnonzero(buyers["buyers"] >= min_buyers)
        if len(self._grouped) < MIN_PRODUCTS:
            msg = (
                f"Only {len(self._grouped)} of {len(buyers)} products have at least {min_buyers} buyers, and grouping "
                f"needs {MIN_PRODUCTS}. Lower min_buyers or pass more transactions."
            )
            raise ValueError(msg)

        self.product_col = product_col
        self._products = pd.Index(buyers["product"])
        self._buyers = buyers["buyers"].to_numpy()
        pairs = self._count_co_buyers(lines, exclude_same_transaction_products)
        self._co_buyers = self._square(pairs, "co_buyers")
        if not self._co_buyers.any():
            separately = " in separate transactions" if exclude_same_transaction_products else ""
            msg = f"No customer bought two different products{separately}, so there is nothing to compare."
            raise ValueError(msg)
        self._distances = self._yules_q_distances(self._square(pairs, "bought_both"), n_customers)

        distances = self._distances[np.ix_(self._grouped, self._grouped)]
        self._tree = linkage(squareform(distances, checks=False), method="average")
        paths = self._split()
        groups = pd.DataFrame(
            {f"group_level_{n}": self._number(paths.str[:n]) for n in range(1, max(paths.str.len().max(), 1) + 1)}
        )
        groups.insert(0, "group", self._number(paths))
        self.df = (
            pd.DataFrame({product_col: self._products, "buyers": self._buyers})
            .join(groups.set_index(self._grouped).astype("Int64"))
            .sort_values(["group", "buyers", product_col], ascending=[True, False, True], ignore_index=True)
        )

    @functools.cached_property
    def substitutes(self) -> pd.DataFrame:
        """Every ordered pair of products, closest first within each product."""
        first, second = np.nonzero(~np.eye(len(self._products), dtype=bool))
        product_1, product_2 = f"{self.product_col}_1", f"{self.product_col}_2"
        return pd.DataFrame(
            {
                product_1: self._products[first],
                product_2: self._products[second],
                "buyers_1": self._buyers[first],
                "buyers_2": self._buyers[second],
                "distance": self._distances[first, second],
                "co_buyers": self._co_buyers[first, second],
                "expected_co_buyers": self._expected_co_buyers(self._co_buyers)[first, second],
            }
        ).sort_values([product_1, "distance", product_2], ignore_index=True)

    def partition_strength(self, label: pd.Series) -> float:
        """Score how far shoppers stay within one value of ``label``; what they hold to most scores highest.

        Args:
            label (pd.Series): Each product's brand, format, size or other label, indexed by product.

        Returns:
            float: 1 = never crossing between values, 0 = crossing as often as popularity alone predicts, below 0 =
                crossing more than that.

        Raises:
            TypeError: If ``label`` is not a pandas Series.
            ValueError: If a product has no label or more than one, or shoppers' products don't cover at least two
                values.
        """
        if not isinstance(label, pd.Series):
            msg = f"label must be a pandas Series indexed by product. Got {type(label).__name__}."
            raise TypeError(msg)
        repeated = label.index[label.index.duplicated()].unique().tolist()
        if len(repeated) > 0:
            msg = f"label has products more than once: {repeated}. Give each product one label."
            raise ValueError(msg)
        values = label.reindex(self._products)
        if values.isna().any():
            msg = f"label has no value for {values.index[values.isna()].tolist()}. Label every product."
            raise ValueError(msg)
        codes = pd.factorize(values)[0]
        crosses = codes[:, None] != codes[None, :]
        expected_co_buyers = self._expected_co_buyers(self._co_buyers)
        expected_crossing = expected_co_buyers[crosses].sum() / expected_co_buyers.sum()
        if np.isclose(expected_crossing, 0):
            raise ValueError("label needs at least two values among the products that share buyers.")
        return float(1 - self._co_buyers[crosses].sum() / self._co_buyers.sum() / expected_crossing)

    @staticmethod
    def _count_buyers(lines: ibis.Table) -> tuple[pd.DataFrame, int]:
        """Count each product's buyers, for up to one product over the limit, and the customers who bought anything."""
        bought = lines.select("customer", "product").distinct()
        buyers = (
            bought.group_by("product")
            .aggregate(buyers=_.count())
            .mutate(n_customers=bought.view()["customer"].nunique().as_scalar())
            .limit(MAX_PRODUCTS + 1)
            .execute()
            # Not in the database: tied distances join in this order, and databases sort names differently
            .sort_values("product", ignore_index=True)
        )
        n_customers = int(buyers["n_customers"].iloc[0]) if len(buyers) > 0 else 0
        return buyers[["product", "buyers"]], n_customers

    @staticmethod
    def _count_co_buyers(lines: ibis.Table, exclude_same_transaction_products: bool) -> pd.DataFrame:
        """Count each pair's shared buyers, with and without those who ever bought the pair in one basket.

        Returns:
            pd.DataFrame: ``product_1``, ``product_2``, ``bought_both`` and ``co_buyers``, one row per pair with a
                shared buyer.
        """
        pair = ["product_1", "product_2"]
        bought = lines.select("customer", "product").distinct()
        other = bought.view()
        pairs = (
            bought.join(other, [bought.customer == other.customer, bought.product < other.product])
            .select(product_1=bought.product, product_2=other.product)
            .group_by(pair)
            .aggregate(bought_both=_.count())
        )
        if not exclude_same_transaction_products:
            return pairs.mutate(co_buyers=_.bought_both).execute()

        lines = lines.distinct()
        other_line = lines.view()
        together = (
            lines.join(
                other_line,
                [
                    lines.customer == other_line.customer,
                    lines.basket == other_line.basket,
                    lines.product < other_line.product,
                ],
            )
            .select(customer=lines.customer, product_1=lines.product, product_2=other_line.product)
            .distinct()
            .group_by(pair)
            .aggregate(same_basket=_.count())
        )
        return (
            pairs.left_join(together, pair)
            .select(*pair, "bought_both", co_buyers=_.bought_both - _.same_basket.fill_null(0))
            .execute()
        )

    def _square(self, pairs: pd.DataFrame, count_col: str) -> np.ndarray:
        """Lay out one row per pair as a symmetric product by product matrix with a zero diagonal."""
        square = np.zeros((len(self._products),) * 2, dtype=np.int64)
        first = self._products.get_indexer(pairs["product_1"])
        second = self._products.get_indexer(pairs["product_2"])
        # get_indexer marks a missing product with -1, which would write its counts to the last product
        if (first < 0).any() or (second < 0).any():
            msg = (
                f"The values of {self.product_col!r} differ between queries. Give each product one spelling if the "
                "column ignores case or trailing spaces, and don't run this while the table is being loaded."
            )
            raise ValueError(msg)
        square[first, second] = square[second, first] = pairs[count_col]
        return square

    def _yules_q_distances(self, bought_both: np.ndarray, n_customers: int) -> np.ndarray:
        """Calculate (1 - Yule's Q) / 2 for every pair, where Q = (ad - bc) / (ad + bc) on the 2x2 purchase table."""
        only_first = (self._buyers[:, None] - bought_both).astype(float)
        neither = n_customers - self._buyers[None, :] - only_first
        np.fill_diagonal(neither, 0)
        if only_first.min() < 0 or neither.min() < 0:
            msg = (
                "The rows changed between queries. Don't run this while the table is being loaded, and call .cache() "
                "on a random sample before passing it."
            )
            raise ValueError(msg)
        agree, differ = self._co_buyers * neither, only_first * only_first.T
        # 0/0 counts as no association, because linkage can't take NaN
        yules_q = np.divide(agree - differ, agree + differ, out=np.zeros_like(agree), where=agree + differ > 0)
        distances = (1 - yules_q) / 2
        np.fill_diagonal(distances, 0)
        return distances

    @staticmethod
    def _expected_co_buyers(co_buyers: np.ndarray) -> np.ndarray:
        """Predict each pair's co-buyers from popularity alone, keeping every product's total.

        Fits ``weight_i * weight_j`` iteratively, because a product can't pair with itself and so row total times
        column total doesn't keep the totals.
        """
        total = co_buyers.sum(axis=0)
        weight = np.sqrt(total / max(np.sqrt(total.sum()), 1e-9) + 1e-12)
        for _iteration in range(POPULARITY_FIT_ITERATIONS):
            weight = np.sqrt(weight * total / np.maximum(weight.sum() - weight, 1e-12))
        expected = np.outer(weight, weight)
        np.fill_diagonal(expected, 0)
        return expected

    @staticmethod
    def _has_groups(co_buyers: np.ndarray) -> bool:
        """Test whether these products' co-buyers depart from popularity by more than a small effect."""
        # A product with no co-buyers always fits exactly, so counting it would only make the others harder to split
        n_products = np.count_nonzero(co_buyers.any(axis=0))
        if n_products < MIN_TESTABLE_PRODUCTS:
            return False
        pairs = np.triu_indices(len(co_buyers), k=1)
        actual, expected = co_buyers[pairs], CustomerDecisionHierarchy._expected_co_buyers(co_buyers)[pairs]
        testable = expected > 1e-9  # noqa: PLR2004 (rounding error on a pair with no co-buyers)
        chi_square = ((actual[testable] - expected[testable]) ** 2 / expected[testable]).sum()
        degrees_of_freedom = n_products * (n_products - 3) / 2
        noncentrality = MIN_SPLIT_EFFECT**2 * actual.sum()
        # Below the mean is never significant, and ncx2.sf overflows near zero
        if chi_square <= degrees_of_freedom + noncentrality:
            return False
        return bool(ncx2.sf(chi_square, degrees_of_freedom, noncentrality) < SPLIT_SIGNIFICANCE)

    def _split(self) -> pd.Series:
        """Follow the tree from the top, splitting each branch that has groups.

        Returns:
            pd.Series: Each grouped product's path of splits, such as "121", where 1 is the better-selling side.
        """
        n_products = len(self._grouped)
        members = [[product] for product in range(n_products)]
        for left, right in self._tree[:, :2].astype(int):
            members.append(members[left] + members[right])
        paths = np.full(n_products, "", dtype=object)
        branches = [(len(members) - 1, "")]
        while len(branches) > 0:
            branch, path = branches.pop()
            products = self._grouped[members[branch]]
            if not self._has_groups(self._co_buyers[np.ix_(products, products)]):
                paths[members[branch]] = path
                continue
            left, right = self._tree[branch - n_products, :2].astype(int)
            if self._buyers[self._grouped[members[left]]].sum() < self._buyers[self._grouped[members[right]]].sum():
                left, right = right, left
            branches += [(left, path + "1"), (right, path + "2")]
        return pd.Series(paths, dtype=str)

    @staticmethod
    def _number(paths: pd.Series) -> np.ndarray:
        """Number the distinct paths from 1 in tree order."""
        return pd.factorize(paths, sort=True)[0] + 1

    def plot(
        self,
        title: str = "Customer Decision Hierarchy",
        x_label: str | None = None,
        y_label: str | None = None,
        ax: Axes | None = None,
        figsize: tuple[int, int] | None = None,
        eyebrow: str | None = None,
        subtitle: str | None = None,
        source_text: str | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> SubplotBase:
        """Plot the dendrogram of the products with a group.

        Args:
            title (str): The title of the plot.
            x_label (str | None): X-axis label; defaults to "Distance" for left/right orientations.
            y_label (str | None): Y-axis label; defaults to "Distance" for top/bottom orientations.
            ax (Axes | None): Axes to plot on; a new figure is created when None.
            figsize (tuple[int, int] | None): Figure size for the new figure.
            eyebrow (str | None): Small uppercase label rendered above the title.
            subtitle (str | None): Supporting copy rendered below the title.
            source_text (str | None): Source annotation.
            **kwargs (Any): Additional keyword arguments forwarded to scipy's ``dendrogram``, such as
                ``orientation`` ("top" by default).

        Returns:
            SubplotBase: The axes the dendrogram was drawn on.
        """
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        orientation = kwargs.get("orientation", "top")
        distance_is_y = orientation in ["top", "bottom"]
        default_x_label, default_y_label = (None, "Distance") if distance_is_y else ("Distance", None)

        dendrogram(self._tree, labels=self._products[self._grouped], ax=ax, **kwargs)

        # These orientations put the products on the opposite side from matplotlib's default
        if orientation == "left":
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
        elif orientation == "bottom":
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")

        # Must follow dendrogram: it rotates the product labels to fit, and its tight_layout reserves room for them
        standard_graph_styles(
            ax=ax,
            title=title,
            x_label=x_label if x_label is not None else default_x_label,
            y_label=y_label if y_label is not None else default_y_label,
            eyebrow=eyebrow,
            subtitle=subtitle,
            source_text=source_text,
            grid_axis="y" if distance_is_y else "x",
        )

        return ax
