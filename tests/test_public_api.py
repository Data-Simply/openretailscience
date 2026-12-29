"""Tests for the package-level public API: short imports, lazy loading and `help()` pages."""

from __future__ import annotations

import functools
import importlib
import inspect
import pkgutil
import pydoc
import re
import subprocess
import sys
from importlib import metadata
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import Mock

import pytest

import openretailscience
from openretailscience import analysis, options, plots, segmentation, utils

if TYPE_CHECKING:
    from types import FunctionType, ModuleType

HELP_PAGE_PACKAGES = [openretailscience, analysis, segmentation, utils, plots]


def _defined_names(module: ModuleType) -> list[str]:
    """List the public classes and functions defined in the module itself, not imported into it."""
    return [
        name
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and (inspect.isclass(obj) or inspect.isfunction(obj))
        and obj.__module__ == module.__name__
    ]


# dir(utils) omits BEFORE_EVENT because it is a constant, and dir(options) includes what options.py imports.
PUBLIC_NAMES = {
    analysis: dir(analysis),
    segmentation: dir(segmentation),
    utils: [*dir(utils), "BEFORE_EVENT"],
    options: _defined_names(options),
}
WRONG_PACKAGE_LOOKUPS = [
    pytest.param(wrong, home, name, id=f"{wrong.__name__}-{name}")
    for home, names in PUBLIC_NAMES.items()
    for name in names
    for wrong in [openretailscience, *PUBLIC_NAMES]
    if wrong is not home
]


def _public_definitions(package: ModuleType) -> dict[str, type | FunctionType]:
    """Map each public class/function defined in the package's modules to that object."""
    definitions = {}
    for module_info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"{package.__name__}.{module_info.name}")
        names = module.__all__ if hasattr(module, "__all__") else _defined_names(module)
        definitions.update({name: getattr(module, name) for name in names})
    return definitions


def _help_page(package: ModuleType) -> str:
    """Render the page `help(package)` prints."""
    return pydoc.plain(pydoc.render_doc(package))


def _raise_attribute_error(name: str) -> NoReturn:
    """Stand in for a dependency whose API changed, so a module fails to import with an AttributeError."""
    msg = f"importing {name} hit a removed dependency attribute"
    raise AttributeError(msg)


class TestSubpackageExports:
    """Each subpackage exports the public classes and functions of its modules."""

    @pytest.mark.parametrize("package", [analysis, segmentation, utils])
    def test_exports_match_module_definitions(self, package: ModuleType) -> None:
        """A class or function added to a module without being exported fails here."""
        exported = {name: getattr(package, name) for name in dir(package)}
        assert exported == _public_definitions(package)

    def test_plots_exports_every_chart_module(self) -> None:
        """A chart module missing from `dir(plots)` is unreachable as `plots.<name>`."""
        assert dir(plots) == sorted(module.name for module in pkgutil.iter_modules(plots.__path__))

    def test_from_import_surfaces_module_import_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`from analysis import name` must not hide why the defining module failed as "cannot import name"."""
        monkeypatch.setattr(importlib, "import_module", _raise_attribute_error)
        with pytest.raises(ImportError) as excinfo:
            __import__(analysis.__name__, fromlist=["CrossShop"])
        assert isinstance(excinfo.value.__cause__, AttributeError)

    @pytest.mark.parametrize(
        ("package", "name"),
        [
            (openretailscience, "analytics"),
            (analysis, "GainLos"),
            (segmentation, "RFMSegmentatoin"),
            (utils, "label_by_conditions"),
            (options, "get_options"),
            (plots, "pie"),
            pytest.param(analysis, "Path", id="name-options-only-imports"),
        ],
    )
    def test_unknown_name_raises_attribute_error(self, package: ModuleType, name: str) -> None:
        """Lazy lookup must not swallow typos, or hasattr() and `from x import y` stop failing."""
        with pytest.raises(AttributeError, match=f"^module '{package.__name__}' has no attribute '{name}'$"):
            getattr(package, name)
        assert not hasattr(package, name)

    @pytest.mark.parametrize("name", ["__wrapped__", "analytics"])
    def test_unknown_name_after_module_is_unloaded(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        """Code that drops a package from sys.modules to re-import it can still hold the old module object."""
        monkeypatch.delitem(sys.modules, openretailscience.__name__)
        assert not hasattr(openretailscience, name)

    def test_unknown_name_when_other_packages_fail_to_import(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An invalid openretailscience.toml stops options importing, which must not escape from hasattr()."""
        monkeypatch.setattr(importlib, "import_module", _raise_attribute_error)
        with pytest.raises(AttributeError, match="has no attribute 'GainLos'") as excinfo:
            analysis.GainLos  # noqa: B018
        assert str(excinfo.value.__cause__).startswith("importing openretailscience.analysis hit")

    def test_unloaded_submodule_lookup_imports_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python looks a submodule up before loading it, so searching the other packages here would load them all."""
        import_module = Mock()
        monkeypatch.setattr(importlib, "import_module", import_module)
        monkeypatch.delattr(openretailscience, "constants")
        assert not hasattr(openretailscience, "constants")
        import_module.assert_not_called()


class TestWrongPackageLookup:
    """A public name looked up in the wrong package says where it lives."""

    @pytest.mark.parametrize(("wrong_package", "home", "name"), WRONG_PACKAGE_LOOKUPS)
    def test_error_gives_the_correct_import(self, wrong_package: ModuleType, home: ModuleType, name: str) -> None:
        """ImportError, because `from x import y` discards an AttributeError's message."""
        with pytest.raises(ImportError) as excinfo:
            getattr(wrong_package, name)
        assert str(excinfo.value) == (
            f"{name!r} is in {home.__name__!r}, not {wrong_package.__name__!r}. Use: from {home.__name__} import {name}"
        )


class TestVersion:
    """`openretailscience.__version__` reports the installed distribution's version."""

    def test_version_matches_installed_metadata(self) -> None:
        """A hard-coded copy would drift, since the release workflow bumps only pyproject.toml."""
        assert openretailscience.__version__ == metadata.version("openretailscience")


class TestLazyLoading:
    """A package's heavy submodules load on first use of one of its names, not on package import."""

    @pytest.mark.parametrize(
        ("package_name", "name", "lazy_module"),
        [
            ("openretailscience", "analysis", "openretailscience.analysis"),
            ("openretailscience", "__version__", "importlib.metadata"),
            ("openretailscience.analysis", "CustomerDecisionHierarchy", "scipy"),
            ("openretailscience.plots", "bar", "matplotlib"),
        ],
    )
    def test_module_loads_on_first_name_access_not_package_import(
        self, package_name: str, name: str, lazy_module: str
    ) -> None:
        """Runs in a fresh interpreter, since this session has already imported every submodule."""
        code = (
            f"import sys, {package_name} as package; "
            f"assert {lazy_module!r} not in sys.modules; "
            f"package.{name}; "
            f"assert {lazy_module!r} in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        ("statement", "not_loaded"),
        [
            ("from openretailscience import constants", ["analysis", "options", "segmentation", "utils"]),
            ("from openretailscience.options import get_option", ["analysis", "segmentation", "utils"]),
            ("from openretailscience.analysis import GainLoss", ["segmentation", "utils"]),
            ("from openretailscience.analysis import cohort", ["segmentation", "utils"]),
            ("from openretailscience.segmentation import rfm", ["analysis", "utils"]),
            ("from openretailscience.utils import date", ["analysis", "segmentation"]),
        ],
    )
    def test_import_does_not_load_other_packages(self, statement: str, not_loaded: list[str]) -> None:
        """Python looks up `__path__` and unloaded submodules through `__getattr__` during a normal import."""
        modules = {f"openretailscience.{name}" for name in not_loaded}
        code = f"import sys; {statement}; assert not {modules!r} & set(sys.modules), {modules!r} & set(sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
        assert result.returncode == 0, result.stderr


class TestHelpPages:
    """`help()` on a package is a map that names the call one level down, not every class's full docs."""

    @pytest.mark.parametrize("package", HELP_PAGE_PACKAGES)
    def test_page_has_no_class_or_function_docs(self, package: ModuleType) -> None:
        """help() renders every name in `__all__` in full, which put whole classes on the package page."""
        assert re.findall(r"^(CLASSES|FUNCTIONS)$", _help_page(package), flags=re.MULTILINE) == []

    @pytest.mark.parametrize("package", HELP_PAGE_PACKAGES)
    def test_page_names_a_working_next_call(self, package: ModuleType) -> None:
        """The one `help(...)` call on the page must resolve to a name the package lists, so it can't go stale."""
        calls = re.findall(r"help\(([\w.]+)\)", _help_page(package))
        assert len(calls) == 1
        child, *rest = calls[0].removeprefix(f"{package.__name__}.").split(".")
        assert child in dir(package)
        assert pydoc.locate(calls[0]) is functools.reduce(getattr, rest, getattr(package, child))

    @pytest.mark.parametrize("package", HELP_PAGE_PACKAGES)
    def test_map_names_every_listed_name(self, package: ModuleType) -> None:
        """A name `dir()` lists but the map omits is invisible to a reader of `help()`."""
        page = _help_page(package)
        assert [name for name in dir(package) if f"`{name}`" not in page] == []
