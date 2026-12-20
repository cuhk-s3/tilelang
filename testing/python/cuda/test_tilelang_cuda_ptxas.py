"""PTXAS configuration and forwarding, without invoking a CUDA compiler."""

import pytest

import tilelang.testing
from tilelang import PassConfigKey as Key
from tilelang.cuda.compile_options import get_cuda_compile_flags, ptxas


def test_fast_math_does_not_request_ptxas_overrides():
    flags = get_cuda_compile_flags({Key.TL_ENABLE_FAST_MATH: True}, cuda_version=(13, 0))
    assert flags == ["--use_fast_math"]


@tilelang.testing.requires_cuda(support_required="compile-only")
def test_ptxas_pass_context_overrides():
    config = {
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 0,
        Key.TL_PTXAS_ALLOW_EXPENSIVE_OPTIMIZATIONS: False,
        Key.TL_PTXAS_DEF_LOAD_CACHE: "cg",
        Key.TL_PTXAS_DEF_STORE_CACHE: "cs",
        Key.TL_PTXAS_FORCE_LOAD_CACHE: "ca",
        Key.TL_PTXAS_FORCE_STORE_CACHE: "wb",
        Key.TL_PTXAS_OPT_LEVEL: 0,
        Key.TL_PTXAS_MAXRREGCOUNT: 64,
    }
    with tilelang.transform.PassContext(config=config) as context, pytest.warns(UserWarning, match="can override"):
        flags = get_cuda_compile_flags(context.config, cuda_version=(12, 6))
    assert flags == [
        "--ptxas-options=--register-usage-level=0",
        "--ptxas-options=--allow-expensive-optimizations=false",
        "--ptxas-options=--def-load-cache=cg",
        "--ptxas-options=--def-store-cache=cs",
        "--ptxas-options=--force-load-cache=ca",
        "--ptxas-options=--force-store-cache=wb",
        "--ptxas-options=--opt-level=0",
        "--ptxas-options=--override-directive-values",
        "--ptxas-options=--maxrregcount=64",
    ]


@tilelang.testing.requires_cuda(support_required="compile-only")
def test_additional_ptxas_pass_context_options(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    config = {
        Key.TL_PTXAS_REG_ALLOC_OPT_LEVEL: 2,
        Key.TL_PTXAS_MINNCTAPERSM: 2,
        Key.TL_PTXAS_FMAD: False,
        Key.TL_PTXAS_DISABLE_OPTIMIZER_CONSTANTS: True,
        Key.TL_PTXAS_OPTIMIZE_FLOAT_ATOMICS: True,
        Key.TL_PTXAS_DONT_MERGE_BASICBLOCKS: True,
        Key.TL_PTXAS_RETURN_AT_END: True,
        Key.TL_PTXAS_FAST_COMPILE: "max",
    }
    with tilelang.transform.PassContext(config=config) as context:
        flags = get_cuda_compile_flags(context.config, cuda_version=(13, 0))
    assert flags == [
        "--ptxas-options=--regAllocOptLevel=2",
        "--ptxas-options=--override-directive-values",
        "--ptxas-options=--minnctapersm=2",
        "--ptxas-options=--fmad=false",
        "--ptxas-options=--disable-optimizer-constants",
        "--ptxas-options=--optimize-float-atomics",
        "--ptxas-options=--dont-merge-basicblocks",
        "--ptxas-options=--return-at-end",
        "--ptxas-options=--Ofast-compile=max",
    ]


@tilelang.testing.requires_cuda(support_required="compile-only")
def test_disabled_ptxas_switches_are_omitted(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    config = {
        Key.TL_PTXAS_DISABLE_OPTIMIZER_CONSTANTS: False,
        Key.TL_PTXAS_OPTIMIZE_FLOAT_ATOMICS: False,
        Key.TL_PTXAS_DONT_MERGE_BASICBLOCKS: False,
        Key.TL_PTXAS_RETURN_AT_END: False,
    }
    with tilelang.transform.PassContext(config=config) as context:
        flags = get_cuda_compile_flags(context.config, cuda_version=(13, 0))
    assert flags == []


def test_explicit_ptxas_flags_override_defaults_and_pass_configs(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    ptxas.PTXAS_VALUES["opt-level"] = 3
    config = {
        Key.TL_DEVICE_COMPILE_FLAGS: ["--ptxas-options=--register-usage-level=2,--fmad=false,--Ofc=min"],
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 5,
        Key.TL_PTXAS_FMAD: True,
        Key.TL_PTXAS_FAST_COMPILE: "max",
    }
    with pytest.warns(UserWarning, match="take precedence"):
        flags = get_cuda_compile_flags(config, cuda_version=(13, 0), compile_flags=["-Xptxas", "-O1"])
    assert flags == [
        "--ptxas-options=--register-usage-level=2,--fmad=false,--Ofc=min",
        "-Xptxas",
        "-O1",
    ]
