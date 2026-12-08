"""Tests for openretailscience.experimental.metrics.base."""

import ibis
import pytest

from openretailscience.experimental.metrics.base import periods_between
from openretailscience.options import ColumnHelper

cols = ColumnHelper()


class TestPeriodsBetween:
    """Tests for the periods_between helper."""

    def test_unhandled_period_raises(self):
        """A period with no counting rule raises instead of being counted in days."""
        weeks = ibis.table({cols.transaction_date: "date"}, name="transactions")
        with pytest.raises(ValueError, match="Unhandled period: 'fortnight'"):
            periods_between(weeks[cols.transaction_date], weeks[cols.transaction_date], "fortnight")
