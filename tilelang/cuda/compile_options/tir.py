"""Manage TileLang's TIR optimization options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Edit these values to set the compiler-wide TIR defaults. None leaves the
# option unspecified. Per-kernel pass configs override individual values.
TIR_VALUES: dict[str, int | bool | str | None] = {
    # tl.UnrollLoop
    "auto_max_step": 32,
    "auto_max_depth": 8,
    "auto_max_extent": 21,
    "explicit_unroll": True,
    "unroll_local_access": False,
    # Scalar pass configs
    "layout_cost_model": "register-count",
    "enable_async_copy": True,
    "disable_vectorize": False,
    "enable_lower_ldgstg": False,
    "disable_loop_unswitching": False,
}

TIR_OPTIONS: dict[str, str | tuple[str, ...]] = {
    "tl.UnrollLoop": ("auto_max_step", "auto_max_depth", "auto_max_extent", "explicit_unroll", "unroll_local_access"),
    "tl.layout_cost_model": "layout_cost_model",
    "tl.enable_async_copy": "enable_async_copy",
    "tirx.disable_vectorize": "disable_vectorize",
    "tl.enable_lower_ldgstg": "enable_lower_ldgstg",
    "tl.disable_loop_unswitching": "disable_loop_unswitching",
}


def get_tir_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge scalar and nested TIR defaults with per-kernel overrides."""
    cfg = pass_configs or {}
    options: dict[str, Any] = {}
    for key, names in TIR_OPTIONS.items():
        if isinstance(names, str):
            value = cfg.get(key, TIR_VALUES[names])
            if value is not None:
                # PassContext represents both Bool and Integer values as IntImm.
                options[key] = bool(value) if getattr(value, "dtype", None) == "bool" else getattr(value, "value", value)
            continue

        overrides = cfg.get(key, {})
        if overrides is None:
            continue
        fields = dict(overrides) if isinstance(overrides, Mapping) else {}
        for name in names:
            # PassContext converts nested dictionaries to TVM attribute objects.
            if isinstance(overrides, Mapping):
                value = overrides.get(name, TIR_VALUES[name])
            else:
                value = getattr(overrides, name, TIR_VALUES[name])
            if value is not None:
                fields[name] = getattr(value, "value", value)
            else:
                fields.pop(name, None)
        if fields:
            options[key] = fields
    return options
