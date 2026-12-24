"""PTXAS configuration and forwarding, without invoking a CUDA compiler."""

import pytest

import tilelang.testing
from tilelang import PassConfigKey as Key
from tilelang.cuda.compile_options import get_cuda_compile_flags, ptxas


def test_ptxas_defaults_reach_compile_flags(monkeypatch):
    defaults = dict.fromkeys(ptxas.PTXAS_VALUES)
    defaults.update(
        {
            "register-usage-level": 6,
            "force-load-cache": "cg",
            "force-store-cache": "cs",
            "maxrregcount": 231,
        }
    )
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", defaults)
    assert get_cuda_compile_flags(None, cuda_version=(13, 0)) == [
        "--ptxas-options=--register-usage-level=6",
        "--ptxas-options=--force-load-cache=cg",
        "--ptxas-options=--force-store-cache=cs",
        "--ptxas-options=--override-directive-values",
        "--ptxas-options=--maxrregcount=231",
    ]


def test_fast_math_does_not_request_ptxas_overrides(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    flags = get_cuda_compile_flags({Key.TL_ENABLE_FAST_MATH: True}, cuda_version=(13, 0))
    assert flags == ["--use_fast_math"]


@tilelang.testing.requires_cuda(support_required="compile-only")
def test_ptxas_pass_context_overrides():
    config = {
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 0,
        Key.TL_PTXAS_FORCE_LOAD_CACHE: "ca",
        Key.TL_PTXAS_FORCE_STORE_CACHE: "wb",
        Key.TL_PTXAS_OPT_LEVEL: 0,
        Key.TL_PTXAS_MAXRREGCOUNT: 64,
    }
    with tilelang.transform.PassContext(config=config) as context:
        flags = get_cuda_compile_flags(context.config, cuda_version=(12, 6))
    assert flags == [
        "--ptxas-options=--register-usage-level=0",
        "--ptxas-options=--force-load-cache=ca",
        "--ptxas-options=--force-store-cache=wb",
        "--ptxas-options=--opt-level=0",
        "--ptxas-options=--override-directive-values",
        "--ptxas-options=--maxrregcount=64",
    ]


def test_none_ptxas_overrides_disable_defaults():
    config = dict.fromkeys(ptxas.PTXAS_OPTIONS)
    assert get_cuda_compile_flags(config, cuda_version=(13, 0)) == []


def test_explicit_ptxas_flags_override_defaults_and_pass_configs(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    ptxas.PTXAS_VALUES["opt-level"] = 3
    config = {
        Key.TL_DEVICE_COMPILE_FLAGS: ["--ptxas-options=--register-usage-level=2,-flcm=cg"],
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 5,
        Key.TL_PTXAS_FORCE_LOAD_CACHE: "ca",
    }
    with pytest.warns(UserWarning, match="take precedence"):
        flags = get_cuda_compile_flags(config, cuda_version=(13, 0), compile_flags=["-Xptxas", "-O1"])
    assert flags == [
        "--ptxas-options=--register-usage-level=2,-flcm=cg",
        "-Xptxas",
        "-O1",
    ]
