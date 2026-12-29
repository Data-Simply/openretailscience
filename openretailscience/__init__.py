"""OpenRetailScience: tools for retail data science.

- `segmentation`: KPIs by segment (`SegTransactionStats`) and customer segmentations (RFM, HML, NLR, thresholds)
- `analysis`: revenue trees, gain-loss switching, cross-shop overlap, cohorts, market baskets and more
- `plots`: one module per chart type, each with a `plot()` function
- `utils`: Ibis helpers for labelling rows and splitting transactions into time periods
- `options`: map your column names onto the standard ones (customer_id, unit_spend, …) when they differ, and rename
  outputs, with `set_option`, `option_context` or an `openretailscience.toml` file; pass other columns to analyses as
  arguments (group_col=, segment_col=)
- `experimental`: APIs that may change without notice
- `skills`: install the bundled AI-agent skill with `install_skills()`

Call help() on a subpackage, such as `help(openretailscience.analysis)`, for its classes and functions.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from openretailscience.core.exports import missing_name_error

if TYPE_CHECKING:
    from types import ModuleType

    from openretailscience import analysis as analysis
    from openretailscience import experimental as experimental
    from openretailscience import options as options
    from openretailscience import plots as plots
    from openretailscience import segmentation as segmentation
    from openretailscience import skills as skills
    from openretailscience import utils as utils

    __version__: str

# Lazy (PEP 562) so `import openretailscience` stays cheap.
__all__ = ["analysis", "experimental", "options", "plots", "segmentation", "skills", "utils"]


def __getattr__(name: str) -> ModuleType | str:
    if name == "__version__":
        return importlib.import_module("importlib.metadata").version(__name__)
    if name not in __all__:
        raise missing_name_error(__name__, name)
    return importlib.import_module(f"{__name__}.{name}")


def __dir__() -> list[str]:
    return __all__
