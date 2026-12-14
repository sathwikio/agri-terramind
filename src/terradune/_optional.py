"""Helpers for lazy optional-dependency imports with actionable install guidance."""

from __future__ import annotations

import importlib
from types import ModuleType


def require_optional_module(
    module_name: str,
    *,
    extra: str,
    feature: str,
) -> ModuleType:
    """Import an optional dependency or raise an actionable ``ImportError``."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        root_pkg = module_name.split(".", 1)[0]
        raise ImportError(
            f"{feature} requires the optional dependency '{root_pkg}', which is not installed. "
            f"Install it with: pip install 'terradune[{extra}]'"
        ) from exc
