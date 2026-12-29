"""Ibis helpers for labelling rows and splitting transactions into time periods.

- keep rows matching any of several conditions, each tagged with its condition's name
  → `filter_and_label_by_condition`
- keep transactions in named date ranges, each tagged with its period's name → `filter_and_label_by_periods`
- keep transactions in windows around each store's, customer's or product's own event date (a competitor
  opening, a sign-up), each tagged with its window's name → `filter_and_label_by_event_periods`
- keep transactions from each key's own event date to one end date, plus same-length windows before it or
  moved back (a year earlier), each tagged with its window's name → `filter_and_label_by_event_to_date`
- split a date range into year-aligned periods for year-on-year comparison → `find_overlapping_periods`
- label each group by whether its items meet a condition (contains, not contains, mixed) → `label_by_condition`

Call help() on a function, such as `help(openretailscience.utils.label_by_condition)`, for its parameters, output
and an example.
"""

from typing import TYPE_CHECKING, NoReturn

from openretailscience.core.exports import missing_name_error
from openretailscience.utils.date import BEFORE_EVENT as BEFORE_EVENT
from openretailscience.utils.date import filter_and_label_by_event_periods as filter_and_label_by_event_periods
from openretailscience.utils.date import filter_and_label_by_event_to_date as filter_and_label_by_event_to_date
from openretailscience.utils.date import filter_and_label_by_periods as filter_and_label_by_periods
from openretailscience.utils.date import find_overlapping_periods as find_overlapping_periods
from openretailscience.utils.filter_and_label import filter_and_label_by_condition as filter_and_label_by_condition
from openretailscience.utils.label import label_by_condition as label_by_condition

# No `__all__`: pydoc would render every listed function in full on this package's help() page.
_EXPORTS = (
    "filter_and_label_by_condition",
    "filter_and_label_by_event_periods",
    "filter_and_label_by_event_to_date",
    "filter_and_label_by_periods",
    "find_overlapping_periods",
    "label_by_condition",
)

if not TYPE_CHECKING:  # type checkers accept any import from a module with a `__getattr__`, misspelt or not

    def __getattr__(name: str) -> NoReturn:
        raise missing_name_error(__name__, name)


def __dir__() -> list[str]:
    return list(_EXPORTS)
