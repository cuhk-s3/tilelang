"""Translate TileLang pass configs into PTXAS arguments."""

from __future__ import annotations

import shlex
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

# Edit these values to set PTXAS defaults. None leaves the option unspecified.
# Per-kernel pass configs override these values. Explicit compiler flags win.
# Keep tuning overrides opt-in so untuned kernels use the toolchain defaults.
PTXAS_VALUES: dict[str, int | bool | str | None] = {
    "register-usage-level": None,
    "allow-expensive-optimizations": None,
    "def-load-cache": None,
    "def-store-cache": None,
    "force-load-cache": None,
    "force-store-cache": None,
    "opt-level": None,
    "maxrregcount": None,
    # Undocumented register-allocation option. Support depends on PTXAS version.
    "regAllocOptLevel": None,
    "minnctapersm": None,
    "fmad": None,
    "disable-optimizer-constants": None,
    "optimize-float-atomics": None,
    "dont-merge-basicblocks": None,
    "return-at-end": None,
    # Levels are "0", "min", "mid", and "max", depending on CUDA version.
    # Leave opt-level unspecified when enabling fast compilation.
    "Ofast-compile": None,
}

# PassConfigKey is a StrEnum. Its string values also work with the normalized
# config passed to the CUDA compile callback by TVM.
PTXAS_OPTIONS = {
    "tl.ptxas_register_usage_level": "register-usage-level",
    "tl.ptxas_allow_expensive_optimizations": "allow-expensive-optimizations",
    "tl.ptxas_def_load_cache": "def-load-cache",
    "tl.ptxas_def_store_cache": "def-store-cache",
    "tl.ptxas_force_load_cache": "force-load-cache",
    "tl.ptxas_force_store_cache": "force-store-cache",
    "tl.ptxas_opt_level": "opt-level",
    "tl.ptxas_maxrregcount": "maxrregcount",
    "tl.ptxas_reg_alloc_opt_level": "regAllocOptLevel",
    "tl.ptxas_minnctapersm": "minnctapersm",
    "tl.ptxas_fmad": "fmad",
    "tl.ptxas_disable_optimizer_constants": "disable-optimizer-constants",
    "tl.ptxas_optimize_float_atomics": "optimize-float-atomics",
    "tl.ptxas_dont_merge_basicblocks": "dont-merge-basicblocks",
    "tl.ptxas_return_at_end": "return-at-end",
    "tl.ptxas_fast_compile": "Ofast-compile",
}

_FLAG_OPTIONS = {
    "disable-optimizer-constants",
    "optimize-float-atomics",
    "dont-merge-basicblocks",
    "return-at-end",
}

_BOOLEAN_OPTIONS = {"allow-expensive-optimizations", "fmad"}

_SHORT_NAMES = {
    "regUsageLevel": "register-usage-level",
    "dlcm": "def-load-cache",
    "dscm": "def-store-cache",
    "flcm": "force-load-cache",
    "fscm": "force-store-cache",
    "O": "opt-level",
    "disable-optimizer-consts": "disable-optimizer-constants",
    "opt-fp-atomics": "optimize-float-atomics",
    "no-bb-merge": "dont-merge-basicblocks",
    "ret-end": "return-at-end",
    "Ofc": "Ofast-compile",
}


def _explicit_ptxas_options(compile_flags: str | Sequence[str] | None) -> set[str]:
    """Find PTXAS options already supplied through NVCC or NVRTC flags."""
    flags = [compile_flags] if isinstance(compile_flags, str) else compile_flags or ()
    tokens = (token for flag in flags for token in shlex.split(str(flag)))
    names = set()
    for token in tokens:
        flag, sep, value = token.partition("=")
        if flag in ("--maxrregcount", "-maxrregcount"):
            names.add("maxrregcount")
        elif flag in ("--ptxas-options", "-Xptxas"):
            if not sep:
                value = next(tokens, "")
            for option in value.split(","):
                name = option.strip().partition("=")[0].lstrip("-")
                # Only a forwarded -O<N> controls PTXAS optimization.
                if name.startswith("O") and name[1:].isdigit():
                    name = "O"
                names.add(_SHORT_NAMES.get(name, name))
    return names


def get_ptxas_options(
    pass_configs: Mapping[str, Any] | None,
    *,
    cuda_version: tuple[int, ...] | None = None,
    compile_flags: str | Sequence[str] | None = None,
) -> list[str]:
    """Return additional arguments for standalone PTXAS in a stable order.

    Explicit compiler flags take precedence and remain in the caller's list.
    Pass the selected toolchain version to enable launch-bound overrides.
    """
    cfg = pass_configs or {}
    values = {}
    for key, name in PTXAS_OPTIONS.items():
        value = cfg.get(key, PTXAS_VALUES[name])
        if value is not None:
            # PassContext can wrap integers and booleans in TVM IntImm nodes.
            # Use their scalar values instead of rendering a TIR expression.
            values[name] = getattr(value, "value", value)
    if not values:
        return []

    explicit = _explicit_ptxas_options(cfg.get("tl.device_compile_flags"))
    explicit.update(_explicit_ptxas_options(compile_flags))
    for name in sorted(explicit.intersection(values)):
        warnings.warn(f"Explicit compiler flags take precedence over the configured value for --{name}.", stacklevel=2)
        del values[name]

    active = explicit.union(values)
    if "minnctapersm" in values and "maxrregcount" in active:
        warnings.warn("--minnctapersm is ignored when --maxrregcount is set. Leave maxrregcount unspecified to use it.", stacklevel=2)
    if "Ofast-compile" in values and str(values["Ofast-compile"]) != "0" and "opt-level" in active:
        warnings.warn(
            "--Ofast-compile can conflict with --opt-level. Leave opt-level unspecified when enabling fast compilation.",
            stacklevel=2,
        )
    for access in ("load", "store"):
        default, force = f"def-{access}-cache", f"force-{access}-cache"
        if default in active and force in active and (default in values or force in values):
            warnings.warn(f"--{force} can override --{default}. Both options are preserved.", stacklevel=2)

    options = []
    for name, value in values.items():
        if name in ("maxrregcount", "minnctapersm") and "override-directive-values" not in explicit:
            # TileLang emits __launch_bounds__, which can supersede these options.
            if cuda_version is not None and cuda_version >= (12, 4):
                if "--override-directive-values" not in options:
                    options.append("--override-directive-values")
            else:
                warnings.warn(f"--{name} may be ignored for kernels with __launch_bounds__.", stacklevel=2)
        if name in _FLAG_OPTIONS:
            if isinstance(value, str):
                if value.lower() not in ("true", "false"):
                    raise ValueError(f"--{name} expects a boolean value, got {value!r}")
                value = value.lower() == "true"
            if bool(value):
                options.append(f"--{name}")
            continue
        if name in _BOOLEAN_OPTIONS:
            value = value.lower() if isinstance(value, str) else str(bool(value)).lower()
        options.append(f"--{name}={value}")
    return options


def get_ptxas_compile_options(
    pass_configs: Mapping[str, Any] | None,
    *,
    cuda_version: tuple[int, ...] | None = None,
    compile_flags: str | Sequence[str] | None = None,
) -> list[str]:
    """Return the PTXAS options wrapped for forwarding through NVCC or NVRTC."""
    options = get_ptxas_options(pass_configs, cuda_version=cuda_version, compile_flags=compile_flags)
    return [f"--ptxas-options={option}" for option in options]
