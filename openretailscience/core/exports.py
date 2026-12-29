"""The error for a name a package doesn't have, shared by the packages' `__getattr__` functions."""

from __future__ import annotations

import importlib
import pkgutil
import sys

_PACKAGES = ("analysis", "options", "segmentation", "utils")


def missing_name_error(package: str, name: str) -> AttributeError | ImportError:
    """Build the error to raise when `package` has no attribute `name`.

    Args:
        package (str): Full name of the package the lookup failed in.
        name (str): The name looked up.

    Returns:
        AttributeError | ImportError: An ImportError with the correct import line if another package exports the
            name, since `from x import y` discards an AttributeError's message. Otherwise an AttributeError.
    """
    unknown_name = AttributeError(f"module {package!r} has no attribute {name!r}")
    # Normal imports look up `__path__` and not-yet-loaded submodules here, and must not load the other packages.
    if name.startswith("_"):
        return unknown_name
    submodules = pkgutil.iter_modules(getattr(sys.modules.get(package), "__path__", []))
    if name in {submodule.name for submodule in submodules}:
        return unknown_name

    for home in (f"openretailscience.{package_name}" for package_name in _PACKAGES):
        try:
            contents = vars(importlib.import_module(home))
        except Exception as err:  # noqa: BLE001 - an invalid openretailscience.toml must not break hasattr()
            unknown_name.__cause__ = unknown_name.__cause__ or err
            continue
        # analysis's names aren't loaded yet, so only `_EXPORTS` has them. `__module__` rules out names a package
        # merely imports, such as `Path` in options.
        defined_in = str(getattr(contents.get(name), "__module__", None))
        if name in contents.get("_EXPORTS", ()) or f"{defined_in}.".startswith(f"{home}."):
            return ImportError(f"{name!r} is in {home!r}, not {package!r}. Use: from {home} import {name}")
    return unknown_name
