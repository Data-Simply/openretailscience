"""Suite-wide test configuration: matplotlib's default style and the Hypothesis profiles."""

import os

import matplotlib as mpl
from hypothesis import settings

# Ignore any machine-wide matplotlibrc, whose fonts and dpi change the label sizes the plot tests measure.
mpl.rcdefaults()

# Examples per property. A property usually runs a query per example, so the local count keeps the pre-commit run
# short; CI can afford more.
DEV_EXAMPLES = 10
CI_EXAMPLES = 50

# No deadline: the first query of a run pays for backend start-up. The ci profile extends Hypothesis's built-in one,
# which derandomizes, suppresses the too_slow health check and disables the example database. A derandomized test's
# examples change only with its source or its strategies, so --hypothesis-profile=ci reproduces a CI failure locally.
settings.register_profile("dev", max_examples=DEV_EXAMPLES, deadline=None)
settings.register_profile("ci", settings.get_profile("ci"), max_examples=CI_EXAMPLES)
settings.load_profile("ci" if os.environ.get("CI") else "dev")
