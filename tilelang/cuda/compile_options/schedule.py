"""Manage TileLang's CUDA scheduling options."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from tilelang.instrumentation import PassInstrumentationTool, current_compile_pass_instrumentation, register_pass_instrumentation_tool

# Edit these defaults to control CUDA compilation. Explicit pass_configs take
# precedence. None preserves the kernel's existing scheduling choice. Restart
# Python after editing this file so the module and compilation caches are fresh.
SCHEDULE_VALUES: dict[str, bool | int | str | Sequence[int] | Mapping[str, str] | None] = {
    # Software pipeline
    "num_stages": 3,
    "coalesced_width": 8,  # Infer each width unless the kernel specifies one.
    "prefer_instruction": "cp_async",
    "gemm_warp_policy": 1,
    "pipeline_stage": [0, 2, 2, 0, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2],
    "pipeline_order": [9, 0, 1, 10, 2, 11, 3, 4, 5, 6, 12, 7, 8, 13, 14, 15, 16],
    "tile_grouping": 1,  # Q tiles per CTA sharing each K/V load in forward attention. None or 1 disables grouping.
    "synchronization": "auto",
    "buffer_reuse": "standard",
    # Optional loop rewrites. True enables a rewrite when its safety checks pass.
    "loop_interchange": True,  # Put the contiguous store dimension innermost.
    "hoist_invariant_load": False,  # Load invariant values once before the loop.
    "reuse_predicate": True,  # Reuse repeated pure conditions.
    "epilogue_fusion": False,  # Fuse pointwise producer and post-processing loops.
    "loop_fusion": False,  # Combine independent loops with equal bounds.
    "reduction_fusion": True,  # Traverse independent reductions together.
    # Minimum slots for shared buffers already rotated by a pipeline.
    "buffer_versions": 1,
    # TMA L2 eviction hints by global buffer name, e.g. {"A": "evict_last", "B": "evict_first"}.
    "per_buffer_cache_policy": {"Q": "evict_normal", "K": "evict_normal", "V": "evict_normal", "dO": "evict_normal"},
}

SCHEDULE_OPTIONS = {f"tl.{name}": name for name in SCHEDULE_VALUES}
LOOP_REWRITE_OPTIONS = (
    "tl.loop_interchange",
    "tl.hoist_invariant_load",
    "tl.epilogue_fusion",
    "tl.loop_fusion",
    "tl.reduction_fusion",
)


def _cache_policies(key: str, policies: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(policies, Mapping):
        raise ValueError(f"{key} requires a mapping from buffer names to eviction policies")
    result = {}
    for buffer, policy in policies.items():
        if not isinstance(buffer, str) or not buffer.strip():
            raise ValueError(f"{key} requires nonempty string buffer names")
        if not isinstance(policy, str) or policy not in ("evict_normal", "evict_first", "evict_last"):
            raise ValueError(f"{key}[{buffer!r}] must be 'evict_normal', 'evict_first' or 'evict_last'")
        result[buffer] = policy
    return result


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
        if name == "per_buffer_cache_policy":
            options[key] = _cache_policies(key, value)
            continue
        scalar = getattr(value, "value", value)
        if key in LOOP_REWRITE_OPTIONS or name == "reuse_predicate":
            # PassContext returns Bool as an IntImm with dtype bool.
            if getattr(value, "dtype", None) == "bool":
                scalar = bool(scalar)
            if type(scalar) is not bool:
                raise ValueError(f"{key} requires a boolean")
        if name in ("tile_grouping", "buffer_versions") and (
            type(scalar) is not int or getattr(value, "dtype", None) == "bool" or not 0 < scalar < 2**31
        ):
            raise ValueError(f"{key} requires a positive 32-bit integer")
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
    """Snapshot mutable scheduling choices independently of mapping insertion order."""
    token = []
    for key, value in get_schedule_options(pass_configs).items():
        if isinstance(value, dict):
            value = tuple(sorted(value.items()))
        elif isinstance(value, list):
            value = tuple(value)
        token.append((key, value))
    return tuple(token)


class _GQAForwardSchedule(PassInstrumentationTool):
    def pipeline_scope(self, base_phase: str):
        # The GQA example compiles a 14-statement forward loop before the
        # 17-statement backward loop. Keep the forward loop in source order.
        if base_phase != "pipeline_cuda" or current_compile_pass_instrumentation().name != "flash_fwd":
            return nullcontext()

        from tvm.ir.transform import PassContext

        ctx = PassContext.current()
        cfg = dict(ctx.config)
        if len(cfg.get("tl.pipeline_stage", ())) != 17 or any(
            list(cfg.get(f"tl.{key}", ())) != SCHEDULE_VALUES[key] for key in ("pipeline_stage", "pipeline_order")
        ):
            return nullcontext()
        cfg["tl.pipeline_stage"] = [0] * 14
        cfg["tl.pipeline_order"] = list(range(14))
        return PassContext(ctx.opt_level, ctx.required_pass, ctx.disabled_pass, ctx.instruments, cfg)


register_pass_instrumentation_tool("gqa_forward_schedule", _GQAForwardSchedule)
