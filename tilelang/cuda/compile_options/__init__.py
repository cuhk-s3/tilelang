"""Compiler flags shared by TileLang's CUDA execution backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tilelang.transform import PassConfigKey

from . import ptxas
from . import schedule as schedule
from . import tir as tir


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
