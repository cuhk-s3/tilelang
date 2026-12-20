"""Manage pass options that can affect generated kernel runtime."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Edit these values to set compiler-wide kernel pass-config defaults. None
# leaves the option unspecified so the existing pass or environment default
# remains in effect. Per-kernel pass configs override individual values.
KERNEL_VALUES: dict[str, int | bool | str | None] = {
    # Warp specialization and copy pipelining
    "disable_warp_specialized": False,
    "enable_auto_warp_specialization": "role_based",
    "use_async_copy": True,
    "layout_cost_model": None,
    "enable_async_copy": True,
    # Matrix and memory instruction lowering
    "disable_wgmma": True,
    "disable_vectorize": False,
    "disable_vectorize_256": True,
    "enable_lower_ldgstg": False,
    "enable_lower_ldgstg_predicated": True,
    # Reduction planning
    "enable_fp32x2_reduction": True,
    "reducer_force_baseline": False,
    # Shared-memory and storage planning
    "enable_aggressive_shared_memory_merge": False,
    "disable_shared_memory_reuse": False,
    # The active pass implementation defaults this to False. Leave it
    # unspecified here so its behavior remains authoritative.
    "merge_static_smem": False,
    "storage_rewrite_detect_inplace": False,
    # Loop and index lowering
    "disable_loop_unswitching": True,
    "loop_unswitching_allow_non_trivial_else": False,
    "config_index_bitwidth": 32,
    # Synchronization and memory safety
    "disable_shuffle_elect": False,
    "disable_thread_storage_sync": False,
    "disable_safe_memory_legalize": False,
}

# Each key is a scalar pass config. Values name the corresponding entry in
# KERNEL_VALUES.
KERNEL_OPTIONS = {
    "tl.disable_warp_specialized": "disable_warp_specialized",
    "tl.enable_auto_warp_specialization": "enable_auto_warp_specialization",
    "tirx.use_async_copy": "use_async_copy",
    "tl.layout_cost_model": "layout_cost_model",
    "tl.enable_async_copy": "enable_async_copy",
    "tl.disable_wgmma": "disable_wgmma",
    "tirx.disable_vectorize": "disable_vectorize",
    "tl.disable_vectorize_256": "disable_vectorize_256",
    "tl.enable_lower_ldgstg": "enable_lower_ldgstg",
    "tl.enable_lower_ldgstg_predicated": "enable_lower_ldgstg_predicated",
    "tl.enable_fp32x2_reduction": "enable_fp32x2_reduction",
    "tl.reducer_force_baseline": "reducer_force_baseline",
    "tl.enable_aggressive_shared_memory_merge": "enable_aggressive_shared_memory_merge",
    "tl.disable_shared_memory_reuse": "disable_shared_memory_reuse",
    "tirx.merge_static_smem": "merge_static_smem",
    "tl.storage_rewrite_detect_inplace": "storage_rewrite_detect_inplace",
    "tl.disable_loop_unswitching": "disable_loop_unswitching",
    "tl.loop_unswitching_allow_non_trivial_else": "loop_unswitching_allow_non_trivial_else",
    "tl.config_index_bitwidth": "config_index_bitwidth",
    "tl.disable_shuffle_elect": "disable_shuffle_elect",
    "tl.disable_thread_storage_sync": "disable_thread_storage_sync",
    "tl.disable_safe_memory_legalize": "disable_safe_memory_legalize",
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
