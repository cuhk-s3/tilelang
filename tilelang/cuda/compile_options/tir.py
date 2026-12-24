"""Manage TileLang's TIR optimization options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

TIR_OPTIONS: dict[str, str | tuple[str, ...]] = {
    "tl.UnrollLoop": ("auto_max_step", "auto_max_extent", "unroll_local_access"),
    "tl.layout_cost_model": "layout_cost_model",
    "tl.enable_async_copy": "enable_async_copy",
}


def get_tir_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Extract scalar and nested TIR options without supplying compiler defaults."""
    cfg = pass_configs or {}
    options: dict[str, Any] = {}
    for key, names in TIR_OPTIONS.items():
        if isinstance(names, str):
            value = cfg.get(key)
            if value is not None:
                # PassContext represents both Bool and Integer values as IntImm.
                options[key] = bool(value) if getattr(value, "dtype", None) == "bool" else getattr(value, "value", value)
            continue

        overrides = cfg.get(key)
        if overrides is None:
            continue
        fields = dict(overrides) if isinstance(overrides, Mapping) else {}
        for name in names:
            # PassContext converts nested dictionaries to TVM attribute objects.
            if isinstance(overrides, Mapping):
                value = overrides.get(name)
            else:
                value = getattr(overrides, name, None)
            if value is not None:
                fields[name] = getattr(value, "value", value)
            else:
                fields.pop(name, None)
        if fields:
            options[key] = fields
    return options
