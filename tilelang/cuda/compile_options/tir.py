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
    # tl.Simplify
    "transitively_prove_inequalities": False,
    "convert_boolean_to_and_of_ors": True,
    "apply_constraints_to_boolean_branches": False,
    "propagate_knowns_to_prove_conditional": False,
    "propagate_knowns_to_simplify_expressions": False,
    "enable_simplify_let_inline": True,
    # Inlining
    "force_let_inline": False,
    "if_stmt_binding_inline_replayable_binds": False,
}

# Tuples identify fields of a nested pass config. Strings identify scalar options.
TIR_OPTIONS = {
    "tl.UnrollLoop": (
        "auto_max_step",
        "auto_max_depth",
        "auto_max_extent",
        "explicit_unroll",
        "unroll_local_access",
    ),
    "tl.Simplify": (
        "transitively_prove_inequalities",
        "convert_boolean_to_and_of_ors",
        "apply_constraints_to_boolean_branches",
        "propagate_knowns_to_prove_conditional",
        "propagate_knowns_to_simplify_expressions",
        "enable_simplify_let_inline",
    ),
    "tl.force_let_inline": "force_let_inline",
    "tl.if_stmt_binding_inline_replayable_binds": "if_stmt_binding_inline_replayable_binds",
}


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
        if isinstance(names, str):
            value = cfg.get(key, TIR_VALUES[names])
            if value is None:
                continue
            # A PassContext represents both Bool and Integer as IntImm.
            if getattr(value, "dtype", None) == "bool":
                value = bool(value)
            else:
                value = getattr(value, "value", value)
            options[key] = value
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
