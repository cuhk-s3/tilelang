from __future__ import annotations

# TODO: Add more documentation for each pass config

import warnings
from enum import StrEnum
from typing import Any


class PassConfigKey(StrEnum):
    """Pass configuration keys for TileLang compiler."""

    ARITH_Z3_RLIMIT = "arith.z3_rlimit"
    """Z3 resource budget for each solver check. Default: 100,000.

    Accepts integers from 0 to 2**32 - 1; 0 means unlimited. This is a
    resource budget, not a timeout or an exact count of search iterations.
    Each new analyzer captures the active PassContext setting, without
    forcing lazy Z3 initialization. Explicit analyzer overrides take priority.
    Supported by pass_configs in tilelang.compile and both @tilelang.jit modes.
    """

    # TileLang specific configs: TL_XX

    TL_DISABLE_BUFFER_INIT_CHECK = "tl.disable_buffer_init_check"
    """Disable the buffer-initialization check. Default: False

    The check warns when a non-global-scope buffer is read before anything
    writes it. It is enabled by default; set this config to True to silence
    it.
    """

    TL_DISABLE_DATA_RACE_CHECK = "tl.disable_data_race_check"
    """Disable data race check in TileLang. Default: True

    The data race check is disabled by default because it can report false
    positives (e.g. shared buffer stores whose per-thread addresses cannot be
    proven distinct). To enable it, set this config to False in pass configs,
    or set the ``TILELANG_ENABLE_DATA_RACE_CHECK`` environment variable to a
    truthy value (e.g. ``1``).
    """

    TL_DISABLE_PRELOWER_SEMANTIC_CHECK = "tl.disable_prelower_semantic_check"
    """Disable Python-side pre-lower semantic checks. Default: False"""

    TL_ENABLE_AUTO_SCHEDULE = "tl.enable_auto_schedule"
    """Enable Ascend auto scheduling. Default: True."""

    # CUDA scheduling overrides managed by cuda.compile_options.schedule.
    TL_NUM_STAGES = "tl.num_stages"
    TL_COALESCED_WIDTH = "tl.coalesced_width"
    TL_PREFER_INSTRUCTION = "tl.prefer_instruction"
    TL_GEMM_WARP_POLICY = "tl.gemm_warp_policy"
    TL_PIPELINE_STAGE = "tl.pipeline_stage"
    TL_PIPELINE_ORDER = "tl.pipeline_order"
    TL_TILE_GROUPING = "tl.tile_grouping"
    TL_SYNCHRONIZATION = "tl.synchronization"
    TL_BUFFER_REUSE = "tl.buffer_reuse"

    TL_ENABLE_FAST_MATH = "tl.enable_fast_math"
    """
        Enable fast math optimization. Default: False
        if enabled, --use_fast_math will be passed to nvcc
    """

    # Per-kernel overrides for tilelang.cuda.compile_options.ptxas.PTXAS_VALUES.
    # Explicit PTXAS flags in compile_flags take precedence over these keys.
    TL_PTXAS_REGISTER_USAGE_LEVEL = "tl.ptxas_register_usage_level"
    """Control how aggressively PTXAS uses registers for optimizations (0 to 10)."""

    TL_PTXAS_DEF_LOAD_CACHE = "tl.ptxas_def_load_cache"
    """Set the default cache modifier for global and generic loads."""

    TL_PTXAS_DEF_STORE_CACHE = "tl.ptxas_def_store_cache"
    """Set the default cache modifier for global and generic stores."""

    TL_PTXAS_FORCE_LOAD_CACHE = "tl.ptxas_force_load_cache"
    """Force the cache modifier for global and generic loads."""

    TL_PTXAS_FORCE_STORE_CACHE = "tl.ptxas_force_store_cache"
    """Force the cache modifier for global and generic stores."""

    TL_PTXAS_OPT_LEVEL = "tl.ptxas_opt_level"
    """Set the PTXAS optimization level independently of the host compiler."""

    TL_PTXAS_MAXRREGCOUNT = "tl.ptxas_maxrregcount"
    """Request a per-thread register limit, overriding launch bounds where supported."""

    TL_PTXAS_MINNCTAPERSM = "tl.ptxas_minnctapersm"
    """Request a minimum number of thread blocks per SM through PTXAS.

    Prefer T.annotate_min_blocks_per_sm for launch bounds. Leave maxrregcount
    unspecified when using this option, since PTXAS otherwise ignores it.
    """

    TL_PTXAS_OPTIMIZE_FLOAT_ATOMICS = "tl.ptxas_optimize_float_atomics"
    """Enable PTXAS optimizations for floating-point atomics.

    Validate floating-point results when enabling this option.
    """

    TL_CUDA_COMPILER = "tl.cuda_compiler"
    """CUDA device compiler for the TVM-FFI execution backend: "nvcc" or "nvrtc".

    Default: "nvcc". NVRTC requires cuda-python, CUDA headers, and the NVRTC
    library. Host IR uses the selected host codegen; target_host="c" requires
    a host C/C++ compiler, including on Windows.
    """

    TL_DEVICE_COMPILE_FLAGS = "tl.device_compile_flags"
    """Additional device compiler flags passed to nvcc/NVRTC.

    Accepts either a string (parsed with shell-like splitting) or a list of
    strings. Typical usage is to provide extra include paths, defines or
    ptxas options, e.g.:

    - "-I/opt/include -DMY_SWITCH=1 --ptxas-options=--verbose"
    - ["-I/opt/include", "-DMY_SWITCH=1", "--ptxas-options=--verbose"]

    These flags are appended to the compiler options used in the tvm_ffi
    CUDA compile callback. Default: None
    """

    TL_EMIT_LINE_DIRECTIVES = "tl.emit_line_directives"
    """Emit ``#line`` directives in generated C-family source from TIR spans,
    mapping generated statements back to their Python source lines. For example,
    with the always-on ``-lineinfo`` for nvcc, PTX ``.loc`` entries point at
    the Python source. Default: 0

    The value is a level:

    - 0 (or False): off.
    - 1 (or True): one directive per statement that owns a TIR span.
    - 2 or more: every emitted source line is re-anchored. Level 1 only anchors
      a statement's first line, so a synthesized statement without a span keeps
      the previous mapping (already advanced past its line), and a statement
      that prints several source lines (for example a vectorized CUDA binary
      op) still drifts inside the statement. Level 2 precedes every emitted
      line, including closing braces, with a fresh directive: a span-less
      statement inherits the nearest enclosing statement's span, then the
      function's span, then the last statement's span, and a function whose
      PrimFunc has no span is mapped to the ``<tilelang-generated>``
      pseudo-source instead of inheriting the previous function's file.

    ``TILELANG_EMIT_LINE_DIRECTIVES`` supplies the same default outside an
    explicit pass config (for example in compile-only tools); it accepts the
    same level values.
    """

    TL_ENABLE_REDUCER_PLAN_VERBOSE = "tl.enable_reducer_plan_verbose"
    """Log each reducer epoch's chosen physical plan (and narrow-plan
    rejection reason) at INFO level during ReducerPlanAndMaterialize.
    Default: False"""

    TL_LAYOUT_COST_MODEL = "tl.layout_cost_model"
    """The cost model that ranks free-mode layout attempts, by name:
    "io-aware" scores estimated global-memory access cost (vector width /
    warp coalescing of every fragment<->global copy, weighted by bytes
    moved) with register count as the tiebreak; "register-count" is the
    total-register-slots-only ordering. When unset, the
    ``TILELANG_LAYOUT_COST_MODEL`` environment variable supplies the
    default. Default: 'register-count'"""

    TL_DISABLE_TMA_LOWER = "tl.disable_tma_lower"
    """Deprecated flag — prevents plain T.copy() from auto-lowering to TMA store.

    Temporarily re-enabled for backward compatibility.
    """

    TL_ENABLE_ASYNC_COPY = "tl.enable_async_copy"
    """Enable lowering eligible global->shared copies to PTX `cp.async`.

    When True (default), TileLang may lower:
    - `T.copy(global -> shared, ...)` to `ptx_cp_async + commit + wait`
    - `T.async_copy(global -> shared, ...)` to `ptx_cp_async + commit` (no wait)
    - plain user-written global->shared copy stores (e.g. in `T.Parallel`) to
      `ptx_cp_async + commit + wait`

    Important: Automatic cp.async lowering is gated by the surrounding loop
    context. TileLang will only auto-enable cp.async when the copy is observed
    inside a software-pipelined loop annotated with `num_stages > 0`
    (e.g. created by `T.Pipelined(..., num_stages=...)` or by pipeline planning).
    Outside such loops, TileLang will prefer synchronous copy lowering even when
    this flag is True.
    You can request local cp.async injection on a specific parallel loop via
    `T.Parallel(..., prefer_async=True)`.

    When False, TileLang will avoid the cp.async lowering path for `T.copy`.
    Explicit `T.async_copy` still requires cp.async support and may error if
    it cannot be lowered.

    Default: True
    """

    TL_ENABLE_LOWER_LDGSTG = "tl.enable_lower_ldgstg"
    """Enable non-predicated LDG/STG lowering for global memory access.
    When enabled, converts Ramp-based global buffer load/store to ldg/stg intrinsics.
    Default: False"""

    TL_ENABLE_VECTORIZE_PLANNER_VERBOSE = "tl.enable_vectorize_planner_verbose"
    """Enable verbose output for vectorize planner. When enabled, prints detailed
    information about each buffer's inferred vector size and which buffer determines
    the final vectorization factor. Useful for debugging vectorization issues.
    Default: False"""

    TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS = "tl.debug_merge_shared_memory_allocations"
    """Enable debug information for merge shared memory allocations. Default: False"""

    TL_DISABLE_LOOP_UNSWITCHING = "tl.disable_loop_unswitching"
    """Disable loop unswitching optimization. Default: False"""

    TL_CPU_PARALLEL = "tl.cpu_parallel"
    """Enable OpenMP parallelization of grid loops for CPU targets.

    Opt-in; default False. When enabled, the grid (blockIdx) loops of a
    T.Kernel launch are lowered to OpenMP parallel loops on the ``c`` target
    (``#pragma omp parallel for [collapse(n)]``) or to
    ``TVMBackendParallelLaunch`` on the ``llvm`` target, and OpenMP compiler
    flags (plus ``-O2``) are injected into the kernel library build. When
    disabled, no annotation is added, no extra pass runs and no extra compile
    flags are injected — the compilation output matches the serial baseline.

    The thread count is a per-kernel property instead: pass
    ``cpu_num_threads`` to ``T.Kernel`` (default: omit the num_threads
    clause and let the OpenMP runtime decide, e.g. via ``OMP_NUM_THREADS``).
    """

    TL_CPU_PARALLEL_MIN_TRIP = "tl.cpu_parallel_min_trip"
    """Minimum total grid trip count for CPU OpenMP parallelization.

    Grids whose total iteration count (product of grid extents) is below this
    threshold stay serial. Default 0 (parallelize whenever ``tl.cpu_parallel``
    is enabled — the master switch itself is the gate); raise it to keep very
    small grids serial.
    """

    TL_AST_PRINT_ENABLE = "tl.ast_print_enable"
    """Enable TIR AST printing for debugging purposes. Default: False"""

    TL_LAYOUT_VISUALIZATION_ENABLE = "tl.layout_visualization_enable"
    """Enable layout inference visualization. Default: False"""

    TL_LAYOUT_VISUALIZATION_FORMATS = "tl.layout_visualization_formats"
    """Layout visualization formats.
    Acceptable values: "pdf", "png", "svg", "all"

    """

    # TIR related configs: TIR_XX

    TIR_ENABLE_EQUIV_TERMS_IN_CSE = "tir.enable_equiv_terms_in_cse_tir"
    """Enable equivalent terms in TIR Common Subexpression Elimination. Default: True"""

    TIR_DISABLE_CSE = "tirx.disable_cse_tir"
    """Disable TIR Common Subexpression Elimination. Default: False"""

    TIR_SIMPLIFY = "tirx.Simplify"
    """Enable/disable TIR simplification passes. Default: True"""

    TIR_DISABLE_STORAGE_REWRITE = "tirx.disable_storage_rewrite"
    """Disable storage rewrite optimization. Default: False"""

    TIR_DISABLE_VECTORIZE = "tirx.disable_vectorize"
    """Disable vectorization optimization. Default: False"""

    TIR_ENABLE_DEBUG = "tirx.enable_debug"
    """Enable debug information in generated code. Default: False"""

    TIR_ADD_LOWER_PASS = "tirx.add_lower_pass"
    """Additional lowering passes to be applied. Default: None"""

    TIR_NOALIAS = "tirx.noalias"
    """Enable pointer non-aliasing assumptions. Default: True"""

    # Output debugging options

    CUDA_KERNELS_OUTPUT_DIR = "cuda.kernels_output_dir"
    """Output directory for generated CUDA kernels. Default: empty string"""

    TL_DISABLE_OUT_OF_BOUND_WARNING = "tl.disable_out_of_bound_warning"
    """Disable out-of-bound access warnings in safe memory access legalization. Default: True"""

    TL_ENABLE_DUMP_IR = "tl.enable_dump_ir"
    """Enable dumping IR during lowering between passes. Default: False"""

    TL_DUMP_IR_DIR = "tl.dump_ir_path"
    """Path to the directory where IR will be dumped. Default: ./dump_ir/"""

    TL_PASS_PROFILE = "tl.pass_profile"
    """Enable per-pass timing profiling. Default: False"""

    TL_PASS_PROFILE_THRESHOLD_MS = "tl.pass_profile_threshold_ms"
    """Only show passes slower than this threshold (ms). 0 = show all. Default: 0"""


_DEPRECATED_PASS_CONFIG_MESSAGES = {
    PassConfigKey.TL_DISABLE_TMA_LOWER.value: (
        "`tl.disable_tma_lower` is deprecated. Use `T.copy(..., disable_tma=True)` per-copy instead."
    ),
}


def normalize_pass_configs(pass_configs: dict[str | PassConfigKey, Any] | None) -> dict[str, Any]:
    """Canonicalize known pass-config keys, apply environment-variable
    defaults, and emit compatibility warnings."""
    from tilelang.env import env, parse_int_level
    from tilelang.cuda.compile_options.kernel import get_kernel_options
    from tilelang.cuda.compile_options.schedule import SCHEDULE_OPTIONS, get_schedule_options
    from tilelang.cuda.compile_options.tir import get_tir_options

    normalized: dict[str, Any] = {}
    warned_keys: set[str] = set()

    for key, value in (pass_configs or {}).items():
        normalized_key = key.value if isinstance(key, PassConfigKey) else key

        normalized[normalized_key] = value

        if normalized_key in _DEPRECATED_PASS_CONFIG_MESSAGES and normalized_key not in warned_keys:
            warnings.warn(_DEPRECATED_PASS_CONFIG_MESSAGES[normalized_key], DeprecationWarning, stacklevel=3)
            warned_keys.add(normalized_key)

    # Merge partial tl.UnrollLoop overrides before lowering and cache lookup.
    normalized.update(get_tir_options(normalized))

    # Inject compiler-wide defaults for options that affect generated kernel
    # code. Explicit pass_configs values take precedence, and None-valued
    # defaults leave the existing pass or environment default in effect.
    normalized.update(get_kernel_options(normalized))

    # Scheduling defaults must participate in cache identity as well as lowering.
    # None-valued entries are unspecified, including during repeated normalization.
    normalized.update(get_schedule_options(normalized))
    for key in SCHEDULE_OPTIONS:
        if key in normalized and normalized[key] is None:
            del normalized[key]

    # Environment-derived defaults; an explicit pass_configs entry wins.
    layout_cost_model = env.get_default_layout_cost_model()
    if layout_cost_model is not None:
        normalized.setdefault(PassConfigKey.TL_LAYOUT_COST_MODEL.value, layout_cost_model)

    line_directive_key = PassConfigKey.TL_EMIT_LINE_DIRECTIVES.value
    if line_directive_key in normalized:
        # Canonicalize bools to 0/1 so the level is stable in kernel cache keys.
        # An explicit value wins, so a malformed environment default must not be
        # parsed (and rejected) when this key is present.
        normalized[line_directive_key] = parse_int_level(normalized[line_directive_key], line_directive_key)
    else:
        emit_line_directives = env.get_default_emit_line_directives()
        if emit_line_directives is not None:
            normalized[line_directive_key] = emit_line_directives

    return normalized
