"""Heavy/Medium/Light/Zero (HML) customer segmentation at fixed 50/80/100 customer percentile cuts.

A `ThresholdSegmentation` subclass. Use `ThresholdSegmentation` for custom cut points and segment names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from openretailscience.segmentation.threshold import ThresholdSegmentation

if TYPE_CHECKING:
    import ibis
    import pandas as pd


class HMLSegmentation(ThresholdSegmentation):
    """Segments customers into Heavy, Medium, Light and Zero spenders based on the total spend.

    Rows with a null customer ID, or the ``data.unknown_customer_value`` ID when that option is set, are left out.

    Examples:
        >>> from openretailscience.segmentation import HMLSegmentation
        >>> hml = HMLSegmentation(df=transactions)
        >>> hml.table.segment_name.value_counts().order_by("segment_name").to_pandas()
          segment_name  segment_name_count
        0        Heavy                  22
        1        Light                  56
        2       Medium                  33
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        value_col: str | None = None,
        agg_func: str = "sum",
        zero_value_customers: Literal["separate_segment", "exclude", "include_with_light"] = "separate_segment",
        group_col: str | list[str] | None = None,
    ) -> None:
        """Segments customers into Heavy, Medium, Light and Zero spenders at fixed percentile cuts.

        The cuts rank customers, not spend values: Light is the lowest-spending 50% of customers,
        Medium the next 30%, Heavy the top 20%, with ties ranked as in `ThresholdSegmentation`.
        ``.df`` has columns customer_id, ``group_col`` if given, the aggregated ``value_col``
        and ``segment_name``.

        Args:
            df (pd.DataFrame | ibis.Table): A dataframe with the transaction data.
                The dataframe must contain a customer_id column.
            value_col (str, optional): The column to aggregate for the segmentation. Any
                spend-like column works (e.g. transaction_id with agg_func="count"). Defaults
                to get_option("column.unit_spend").
            agg_func (str, optional): The aggregation function to use when grouping by customer_id.
                Defaults to "sum".
            zero_value_customers (Literal["separate_segment", "exclude", "include_with_light"], optional):
                "separate_segment" puts zero spenders in a "Zero" segment, "exclude" drops them,
                "include_with_light" ranks them with everyone, so enough of them can spill past Light.
                Defaults to "separate_segment".
            group_col (str | list[str] | None, optional): Column(s) to group by when calculating segments. When
                specified, percentiles are computed within each group. For example, group_col="store_id"
                computes the segments within each store. Defaults to None.
        """
        thresholds = [0.500, 0.800, 1]
        segments = ["Light", "Medium", "Heavy"]
        super().__init__(
            df=df,
            value_col=value_col,
            agg_func=agg_func,
            thresholds=thresholds,
            segments=segments,
            zero_value_customers=zero_value_customers,
            group_col=group_col,
        )
