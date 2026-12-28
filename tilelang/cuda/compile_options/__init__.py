"""Per-kernel compiler options shared by TileLang's CUDA execution backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tilelang.transform import PassConfigKey

from . import ptxas, schedule, tir


def merge_dials(dials: Mapping[str, Mapping[str, Any]], pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Snapshot JIT dials as pass configs, with explicit pass configs taking precedence."""
    if not isinstance(dials, Mapping):
        raise TypeError("dials must be a mapping of compiler stages to options")
    schemas = {"schedule": schedule.SCHEDULE_OPTIONS, "tir": tir.TIR_OPTIONS, "ptxas": ptxas.PTXAS_OPTIONS}
    configs = {}
    for stage, values in dials.items():
        if stage not in schemas and stage != "pipeline":
            raise ValueError(f"Unknown dials stage {stage!r}; expected schedule, tir, ptxas or pipeline")
        if not isinstance(values, Mapping):
            raise TypeError(f"dials.{stage} must be a mapping")
        remaining = dict(values)
        if stage == "pipeline":
            configs[PassConfigKey.TL_PIPELINE.value] = remaining
            continue
        for key, names in schemas[stage].items():
            if isinstance(names, str):
                value = remaining.pop(names, None)
                if value is not None:
                    configs[key] = value
            else:
                fields = {}
                for name in names:
                    value = remaining.pop(name, None)
                    if value is not None:
                        fields[name] = value
                if fields:
                    configs[key] = fields
        if remaining:
            raise ValueError(f"Unknown option in dials.{stage}: {next(iter(remaining))!r}")

    for key, value in (pass_configs or {}).items():
        if key in ("tl.UnrollLoop", PassConfigKey.TL_PIPELINE) and key in configs and isinstance(value, Mapping):
            configs[key].update(value)
        else:
            configs[key] = value
    if PassConfigKey.TL_PIPELINE in configs:
        from tilelang.cuda.pipeline import normalize_pipeline

        pipeline = normalize_pipeline(configs.pop(PassConfigKey.TL_PIPELINE))
        if pipeline:
            configs[PassConfigKey.TL_PIPELINE.value] = pipeline
    configs.update(schedule.get_schedule_options(configs))
    return configs


def compile_options_cache_token(pass_configs: Mapping[str, Any] | None) -> tuple:
    """Identify the effective dials in the JIT and autotuner's in-process caches."""
    if not pass_configs:
        return ()
    options = schedule.get_schedule_options(pass_configs)
    options.update(tir.get_tir_options(pass_configs))
    if pipeline := pass_configs.get(PassConfigKey.TL_PIPELINE):
        options[PassConfigKey.TL_PIPELINE.value] = dict(pipeline)
    for key in ptxas.PTXAS_OPTIONS:
        value = pass_configs.get(key)
        if value is not None:
            options[key] = getattr(value, "value", value)
    token = []
    for key, value in options.items():
        if isinstance(value, dict):
            value = tuple(sorted(value.items()))
        elif isinstance(value, list):
            value = tuple(value)
        token.append((key, value))
    return tuple(token)


def get_cuda_compile_flags(
    pass_configs: Mapping[str, Any] | None,
    *,
    cuda_version: tuple[int, ...],
    compile_flags: str | Sequence[str] | None = None,
) -> list[str]:
    """Combine device flags and CUDA defaults without mutating the caller's config.

    TVM-FFI already merges compile_flags into the pass context. Deferred
    compilation and SASS inspection supply the two inputs separately.
    """
    cfg = pass_configs or {}
    flags = []
    for source in (cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS), compile_flags):
        if source:
            flags.extend([source] if isinstance(source, str) else source)
    if cfg.get(PassConfigKey.TL_ENABLE_FAST_MATH, False):
        flags.append("--use_fast_math")
    flags.extend(ptxas.get_ptxas_compile_options(cfg, cuda_version=cuda_version, compile_flags=compile_flags))
    return flags
