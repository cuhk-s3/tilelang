"""Manage pass options that can affect generated kernel runtime."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Edit these values to set compiler-wide kernel pass-config defaults. None
# leaves the option unspecified so the existing pass or environment default
# remains in effect. Per-kernel pass configs override individual values.
KERNEL_VALUES: dict[str, bool | str | None] = {
    "layout_cost_model": None,
    "enable_async_copy": True,
    "disable_vectorize": False,
    "enable_lower_ldgstg": False,
    "disable_loop_unswitching": True,
}

# Each key is a scalar pass config. Values name the corresponding entry in
# KERNEL_VALUES.
KERNEL_OPTIONS = {
    "tl.layout_cost_model": "layout_cost_model",
    "tl.enable_async_copy": "enable_async_copy",
    "tirx.disable_vectorize": "disable_vectorize",
    "tl.enable_lower_ldgstg": "enable_lower_ldgstg",
    "tl.disable_loop_unswitching": "disable_loop_unswitching",
}


def get_kernel_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return managed kernel pass configs with explicit values over defaults.

    Pass-config normalization applies these defaults before creating a
    ``PassContext``. Explicit per-kernel values continue to take precedence.
    """
    cfg = pass_configs or {}
    options = {}
    for key, name in KERNEL_OPTIONS.items():
        value = cfg.get(key, KERNEL_VALUES[name])
        if value is None:
            continue
        # PassContext represents both Bool and Integer values as IntImm.
        if getattr(value, "dtype", None) == "bool":
            value = bool(value)
        else:
            value = getattr(value, "value", value)
        options[key] = value
    return options
