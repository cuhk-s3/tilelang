"""Manage TileLang's TIR optimization options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Edit these values to set the compiler-wide TIR defaults. None leaves the
# option unspecified. Per-kernel pass configs override individual values.
TIR_VALUES: dict[str, int | bool | None] = {
    # tl.UnrollLoop
    "auto_max_step": 512,
    "auto_max_depth": 1,
    "auto_max_extent": 4,
    "explicit_unroll": True,
    "unroll_local_access": False,
}

TIR_OPTIONS = {"tl.UnrollLoop": tuple(TIR_VALUES)}


def get_tir_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return managed TIR pass configs with configured values over defaults.

    This helper is used by pass-config normalization before a compiler
    ``PassContext`` is created. Keeping the defaults here means changing one
    value in this module changes every normal compilation entry point, while
    explicit per-kernel values continue to take precedence.
    """
    cfg = pass_configs or {}
    options = {}
    for key, names in TIR_OPTIONS.items():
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
