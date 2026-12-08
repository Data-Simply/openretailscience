"""Suite-wide test configuration: the Hypothesis profiles every property test runs under."""

import os

from hypothesis import settings

# Examples per property. A property usually runs a query per example, so the local count keeps the pre-commit run
# short; CI can afford more.
DEV_EXAMPLES = 10
CI_EXAMPLES = 50

# No deadline: the first query of a run pays for backend start-up. CI replays the same examples on every run, so a
# failure there is a regression in the change under test.
settings.register_profile("dev", max_examples=DEV_EXAMPLES, deadline=None)
settings.register_profile("ci", max_examples=CI_EXAMPLES, deadline=None, derandomize=True, print_blob=True)
settings.load_profile("ci" if os.environ.get("CI") else "dev")
