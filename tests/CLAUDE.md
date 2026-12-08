# Test Writing Guidelines

Every test imports and calls OpenRetailScience code, and its assertions check what its name claims and can fail.

## Write

- Group related tests in a class per module or class under test. Imports go at the top of the module, never inside a
  test.
- Compare frames with `assert_frame_equal` against an expected frame rather than asserting cell by cell. Don't pass
  `check_dtype=False`; build the expected frame with the right dtypes so dtype regressions fail.
- Parametrize instead of adding a test whose setup, assertion or expected exception matches an existing one in the
  class with different inputs, even when it targets a different parameter.
- Cover threshold values and limits.
- Use realistic retail data (customer, store and transaction values), not "A"/"B"/"test".
- Name columns with `ColumnHelper` (`cols.store_id`), not string literals, so tests survive changed option defaults.
- Compare against package constants (colors, formats), not hardcoded copies.
- Share setup through pytest fixtures.
- Mock only external dependencies (databases, APIs, file and network I/O), never package logic.

## Property tests

Use Hypothesis for a rule that must hold on any input: totals that add up across groupings, two functions that
must agree, a scoped result that must equal the same call on filtered data. Keep example tests for exact values.

- Draw data from the strategies in `tests/strategies.py` (`from strategies import transactions`). Add a new
  strategy there, not in a test module, so other modules can reuse it.
- A property sits in the test class of the code it checks. One that ties several modules together gets its own
  test module beside them.
- Don't set `max_examples` or `deadline` on a test. The profiles in `tests/conftest.py` set them for the whole
  suite; pass `--hypothesis-profile=ci` to run the larger count locally.
- Check that generated data reaches the behaviour: a frame too sparse to produce the value under test passes
  without testing anything. Tighten the strategy's arguments (`min_lines`) rather than discarding examples.
- When a property fails, pin the shrunk example as an ordinary test before fixing the code.

## Don't

- Test pandas, the standard library or Python built-ins without exercising package code.
- Assert only `is not None`, `isinstance`, `hasattr` or `callable`, or write an assertion that can't fail.
- Assert only that something changed (`filtered.shape != unfiltered.shape`) or exists (`len(x) > 0`) when the result
  is knowable. Assert `len(filtered) == 5` and `(filtered["price"] > 100).all()`, and pin counts to their source
  (`len(bar_labels) == len(bars)`) so a regression that drops all but one item fails.
- Assert on internal state (`obj._cache == {...}`). Private method outputs are fine (`obj._calculate(5) == 10`).
- Test that a constant, class name or config default equals its definition. Test that package code uses the
  configured value.
