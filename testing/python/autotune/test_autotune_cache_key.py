"""Tests for auto-tuner cache-key identity."""

import inspect
import threading
from dataclasses import replace

from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import CompileArgs, ProfileArgs


def _kernel(block_size=128):
    return block_size


def _cache_key(compile_args=None, profile_args=None):
    tuner = AutoTuner(_kernel, configs=[{"block_size": 128}])
    tuner.compile_args = compile_args or CompileArgs()
    tuner.profile_args = profile_args or ProfileArgs()
    return tuner.generate_cache_key(inspect.signature(_kernel).parameters, {})


def test_cache_key_includes_output_indices():
    base_args = CompileArgs(out_idx=[0])

    assert _cache_key(compile_args=base_args) != _cache_key(compile_args=replace(base_args, out_idx=[1]))


def test_cache_key_tracks_ptxas_dials(monkeypatch):
    from tilelang.contrib import nvcc
    from tilelang.cuda.compile_options import merge_dials

    monkeypatch.setattr(nvcc, "get_nvcc_version", lambda: (13, 0))
    tuner = AutoTuner(_kernel, configs=[{"block_size": 128}])
    parameters = inspect.signature(_kernel).parameters

    def key(level):
        configs = merge_dials({"ptxas": {"opt-level": level}})
        tuner.set_compile_args(target={"kind": "cuda", "arch": "sm_80"}, execution_backend="tvm_ffi", pass_configs=configs)
        return tuner.generate_cache_key(parameters, {})

    assert key(1) != key(2)


def test_cache_key_includes_profile_validation_and_input_behavior():
    base_args = ProfileArgs(skip_check=False, cache_input_tensors=False)

    variants = (
        replace(base_args, skip_check=True),
        replace(base_args, cache_input_tensors=True),
    )

    base_key = _cache_key(profile_args=base_args)
    assert all(base_key != _cache_key(profile_args=variant) for variant in variants)


def test_cache_key_is_disabled_for_profile_callbacks():
    lock = threading.Lock()

    def callback(value):
        with lock:
            return value

    for callback_field in ("ref_prog", "supply_prog", "manual_check_prog"):
        assert _cache_key(profile_args=ProfileArgs(**{callback_field: callback})) is None
