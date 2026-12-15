"""Backward-compatibility alias for the renamed ``terradune`` package.

All modules now live under ``terradune``. Importing ``agri_terramind`` or any
``agri_terramind.<submodule>`` transparently resolves to the corresponding
``terradune`` module object so existing M0-M5 scripts and tests remain
100% compatible without code duplication.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from collections.abc import Sequence
from types import ModuleType

import terradune as _terradune

__version__ = _terradune.__version__


class _AgriTerraMindAliasLoader(importlib.abc.Loader):
    """Loader that maps ``agri_terramind.<submod>`` to ``terradune.<submod>``."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        target = importlib.import_module(self._target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: ModuleType) -> None:
        # Target module is already executed by importlib.import_module.
        return None


class _AgriTerraMindAliasFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder redirecting ``agri_terramind.*`` imports to ``terradune.*``."""

    _PREFIX = "agri_terramind."

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(self._PREFIX):
            return None
        target_name = "terradune." + fullname[len(self._PREFIX) :]
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_AgriTerraMindAliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


def _install_alias_finder() -> None:
    if not any(isinstance(f, _AgriTerraMindAliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AgriTerraMindAliasFinder())


_install_alias_finder()
