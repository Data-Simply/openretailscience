"""Tests for openretailscience.core.decimals."""

import ibis

from openretailscience.core.decimals import decimals_to_float


class TestDecimalsToFloat:
    """Tests for the decimals_to_float helper function."""

    def test_casts_measures_but_not_keys(self):
        """Measures of any scale become floats; an ID doesn't, as floats can't tell IDs above 2^53 apart."""
        table = ibis.table(
            {
                "customer_id": "decimal(38, 0)",
                "units": "decimal(38, 0)",
                "spend": "decimal(38, 2)",
                "avg_cost": "decimal(18, 4)",
                "transactions": "int64",
            },
            name="customer_spend",
        )

        result = decimals_to_float(table, keys=["customer_id"])

        assert result.schema() == ibis.schema(
            {
                "customer_id": "decimal(38, 0)",
                "units": "float64",
                "spend": "float64",
                "avg_cost": "float64",
                "transactions": "int64",
            },
        )
