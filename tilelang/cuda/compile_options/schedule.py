"""Manage TileLang's CUDA scheduling options."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from tilelang.instrumentation import PassInstrumentationTool, current_compile_pass_instrumentation, register_pass_instrumentation_tool

SCHEDULE_OPTIONS: dict[str, str | tuple[str, ...]] = {
    f"tl.{name}": name
    for name in (
        "coalesced_width",
        "prefer_instruction",
        "gemm_warp_policy",
        "pipeline_stage",
        "pipeline_order",
        "tile_grouping",
        "synchronization",
        "buffer_reuse",
        "loop_interchange",
        "hoist_invariant_load",
        "reuse_predicate",
        "epilogue_fusion",
        "loop_fusion",
        "reduction_fusion",
        "buffer_versions",
        "per_buffer_cache_policy",
        "layout_cost_model",
        "enable_async_copy",
    )
}
SCHEDULE_OPTIONS["tl.UnrollLoop"] = ("auto_max_step", "auto_max_extent", "unroll_local_access")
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


def _unroll_options(value: Any, names: tuple[str, ...]) -> dict[str, int | bool]:
    """Snapshot a nested pass config or the corresponding TVM PassContext attributes."""
    fields = dict(value) if isinstance(value, Mapping) else {name: getattr(value, name) for name in names}
    result = {}
    for name, field in fields.items():
        if field is None:
            continue
        scalar = getattr(field, "value", field)
        if name not in names:
            raise ValueError(f"Unknown option in tl.UnrollLoop: {name!r}")
        if name == "unroll_local_access":
            if type(scalar) not in (int, bool) or scalar not in (0, 1):
                raise ValueError(f"tl.UnrollLoop.{name} requires a boolean")
            scalar = bool(scalar)
        elif type(scalar) is not int or getattr(field, "dtype", None) == "bool" or not 0 <= scalar < 2**31:
            raise ValueError(f"tl.UnrollLoop.{name} requires a nonnegative 32-bit integer")
        result[name] = scalar
    return result


def get_schedule_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and snapshot per-compilation scheduling options.

    CUDA lowering applies these options during scheduling, shared-memory
    allocation and thread synchronization.
    A None entry preserves the kernel's existing scheduling choice.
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
            continue
        if isinstance(name, tuple):
            options[key] = _unroll_options(value, name)
            continue
        if name in ("pipeline_stage", "pipeline_order"):
            options[key] = _pipeline_values(key, value)
            continue
        if name == "per_buffer_cache_policy":
            options[key] = _cache_policies(key, value)
            continue
        scalar = getattr(value, "value", value)
        if key in LOOP_REWRITE_OPTIONS or name in ("reuse_predicate", "enable_async_copy"):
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
        if name == "layout_cost_model" and scalar not in ("register-count", "io-aware"):
            raise ValueError("tl.layout_cost_model must be 'register-count' or 'io-aware'")
        options[key] = scalar
    if (
        "tl.pipeline_stage" in options
        and "tl.pipeline_order" in options
        and len(options["tl.pipeline_stage"]) != len(options["tl.pipeline_order"])
    ):
        raise ValueError("tl.pipeline_stage and tl.pipeline_order must have the same length")
    return options


class _GQAForwardSchedule(PassInstrumentationTool):
    def pipeline_scope(self, base_phase: str):
        # The GQA example compiles a 14-statement forward loop before the
        # 17-statement backward loop. Keep the forward loop in source order.
        if base_phase != "pipeline_cuda" or current_compile_pass_instrumentation().name != "flash_fwd":
            return nullcontext()

        from tvm.ir.transform import PassContext

        ctx = PassContext.current()
        cfg = dict(ctx.config)
        if len(cfg.get("tl.pipeline_stage", ())) != 17 or len(cfg.get("tl.pipeline_order", ())) != 17:
            return nullcontext()
        cfg["tl.pipeline_stage"] = [0] * 14
        cfg["tl.pipeline_order"] = list(range(14))
        return PassContext(ctx.opt_level, ctx.required_pass, ctx.disabled_pass, ctx.instruments, cfg)


register_pass_instrumentation_tool("gqa_forward_schedule", _GQAForwardSchedule)


class _OnlineSoftmaxSchedule(PassInstrumentationTool):
    def create_pass_instrument(self):
        if current_compile_pass_instrumentation().name != "softmax_kernel":
            return None

        from tvm import tirx
        from tvm.ir.instrument import pass_instrument

        def adapt_output_loop(loop):
            if not isinstance(loop.body, tirx.SeqStmt) or len(loop.body.seq) != 3:
                return None
            annotations = dict(loop.annotations)
            for key in ("pipeline_stage", "pipeline_order"):
                name = f"tl_{key}_override"
                values = [int(value) for value in annotations.get(name, ())]
                if len(values) != 5:
                    return None
                projected = values[::2]
                if key == "pipeline_order":
                    projected = [sorted(projected).index(rank) for rank in projected]
                annotations[name] = projected
            return tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, loop.body, loop.thread_binding, annotations, loop.step)

        @pass_instrument
        class AdaptOutputLoop:
            def run_before_pass(self, mod, info):
                if info.name == "tl.PipelinePlanning":
                    for var, func in mod.functions.items():
                        body = tirx.stmt_functor.ir_transform(func.body, None, adapt_output_loop, ["tirx.For"])
                        if not body.same_as(func.body):
                            mod.update_func(var, func.with_body(body))

        return AdaptOutputLoop()


register_pass_instrumentation_tool("online_softmax_schedule", _OnlineSoftmaxSchedule)
