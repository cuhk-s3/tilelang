"""Manage TileLang's CUDA scheduling options."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Edit these defaults to control CUDA compilation. Explicit pass_configs take
# precedence. None preserves the kernel's existing scheduling choice. Restart
# Python after editing this file so the module and compilation caches are fresh.
SCHEDULE_VALUES: dict[str, int | str | Sequence[int] | None] = {
    # Software pipeline
    "num_stages": 1,
    "coalesced_width": None,  # Infer each width unless the kernel specifies one.
    "prefer_instruction": "cp_async",
    "gemm_warp_policy": 1,
    "pipeline_stage": None,
    "pipeline_order": None,
    "tile_grouping": None,  # Q tiles per CTA sharing each K/V load in forward attention. None or 1 disables grouping.
    "synchronization": None,
    "buffer_reuse": None,
}

SCHEDULE_OPTIONS = {f"tl.{name}": name for name in SCHEDULE_VALUES}


def _pipeline_values(key: str, values: Sequence[int]) -> list[int]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{key} requires a nonempty sequence of integers")
    result = []
    for item in values:
        value = getattr(item, "value", item)
        if type(value) is not int or getattr(item, "dtype", None) == "bool" or not 0 <= value < 2**31 - 1:
            raise ValueError(f"{key} requires nonnegative integers below 2147483647")
        result.append(value)
    if key == "tl.pipeline_order" and sorted(result) != list(range(len(result))):
        raise ValueError("tl.pipeline_order must be a permutation of 0 through the statement count minus one")
    return result


def get_schedule_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge managed defaults with explicit per-compilation scheduling options.

    CUDA lowering applies these options during scheduling, shared-memory
    allocation and thread synchronization.
    A None entry in pass_configs uses the managed default.
    Tile grouping preserves kernels with explicit pipeline order/stage schedules
    and leaves unmatched kernels unchanged. Explicit async-copy
    APIs retain their instruction contracts. Copy instruction preferences apply
    only to compatible global/shared memory directions.
    """
    cfg = pass_configs or {}
    options = {}
    for key, name in SCHEDULE_OPTIONS.items():
        value = cfg.get(key)
        if value is None:
            value = SCHEDULE_VALUES[name]
        if value is None:
            continue
        if name in ("pipeline_stage", "pipeline_order"):
            options[key] = _pipeline_values(key, value)
            continue
        scalar = getattr(value, "value", value)
        if name == "tile_grouping" and (type(scalar) is not int or getattr(value, "dtype", None) == "bool" or not 0 < scalar < 2**31):
            raise ValueError("tl.tile_grouping requires a positive 32-bit integer")
        if name == "synchronization" and scalar not in ("auto", "conservative", "deduplicate"):
            raise ValueError("tl.synchronization must be 'auto', 'conservative' or 'deduplicate'")
        if name == "buffer_reuse" and scalar not in ("off", "standard", "aggressive"):
            raise ValueError("tl.buffer_reuse must be 'off', 'standard' or 'aggressive'")
        options[key] = scalar
    if "tl.pipeline_stage" in options and "tl.pipeline_order" in options:
        if len(options["tl.pipeline_stage"]) != len(options["tl.pipeline_order"]):
            raise ValueError("tl.pipeline_stage and tl.pipeline_order must have the same length")
    return options


def schedule_cache_token(pass_configs: Mapping[str, Any] | None = None) -> tuple:
    """Snapshot scheduling choices, including mutable stage and order lists."""
    options = get_schedule_options(pass_configs)
    return tuple((key, tuple(value) if isinstance(value, list) else value) for key, value in options.items())
