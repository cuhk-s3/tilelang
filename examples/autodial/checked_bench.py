"""Time JIT calls exercised by the examples' reference checks."""

from functools import partial

import tilelang
from tilelang.profiler import do_bench


def with_dials(original, dials):
    """Preserve the example's JIT options when tuning a single target."""
    return tilelang.jit(
        out_idx=original.out_idx,
        pass_configs=original.pass_configs,
        compile_flags=original.compile_flags,
        target=original.target,
        target_host=original.target_host,
        execution_backend=original.execution_backend,
        dials=dials,
    )(original.func.orig_func)


def checked_bench(module, target, dials, check, *args, **kwargs):
    original = getattr(module, target)
    tuned = with_dials(original, dials)
    calls = []

    def compile_kernel(*params, **options):
        kernel = tuned(*params, **options)

        def capture(*inputs, **named_inputs):
            call = partial(kernel, *inputs, **named_inputs)
            calls.append(call)
            return call()

        return capture

    setattr(module, target, compile_kernel)
    try:
        check(*args, **kwargs)
    finally:
        setattr(module, target, original)
    if len(calls) != 1:
        raise RuntimeError(f"Expected one checked call to {target}, got {len(calls)}")
    return do_bench(calls[0])


def checked_gqa(module, dials):
    """Make the example's diagnostic-only allclose check fatal before CUPTI timing."""
    import torch

    def check(name, expect, actual, atol, rtol):
        torch.testing.assert_close(actual, expect, atol=atol, rtol=rtol, msg=lambda message: f"{name}: {message}")

    module.flashattn = with_dials(module.flashattn, dials)
    module.assert_close = check
    torch.manual_seed(42)
    module.main(batch=1, max_cache_seqlen=2048)
    return module.run_regression_perf(batch=1, max_cache_seqlen=2048)


def checked_nsa_script(source, target, dials):
    """Run the complete script-only NSA check, then replay its selected eager call."""
    import runpy
    import sys
    from unittest.mock import patch

    calls = []
    jit = tilelang.jit

    def configure(*args, **options):
        if args:
            return jit(*args, **options)

        def decorate(function):
            if function.__name__ != target:
                return jit(**options)(function)
            kernel = jit(**options, dials=dials)(function)

            def capture(*inputs, **kwargs):
                calls.append(partial(kernel, *inputs, **kwargs))
                return calls[-1]()

            return capture

        return decorate

    with patch.object(sys, "path", [str(source.parent), *sys.path]), patch.object(tilelang, "jit", configure):
        runpy.run_path(str(source), run_name="__main__")
    if len(calls) != 1:
        raise RuntimeError(f"Expected one checked call to {target}, got {len(calls)}")
    call = calls[0]

    def replay():
        if target == "tilelang_kernel_bwd_dqkv":
            call.args[6].zero_()
        call()

    return do_bench(replay)
