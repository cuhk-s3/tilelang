import pytest

from tilelang import tvm
from tilelang.cuda.compile_options import compile_options_cache_token, merge_dials
from tilelang.cuda.compile_options.schedule import get_schedule_options
from tilelang.cuda.compile_options.tir import get_tir_options
from tilelang.transform.pass_config import normalize_pass_configs


def test_tir_dials_reach_pass_context():
    options = {"layout_cost_model": "io-aware", "enable_async_copy": False, "auto_max_step": 64, "unroll_local_access": 1}
    normalized = normalize_pass_configs(merge_dials({"tir": options}))
    assert normalized["tl.layout_cost_model"] == "io-aware"
    assert normalized["tl.enable_async_copy"] is False
    assert normalized["tl.UnrollLoop"] == {"auto_max_step": 64, "unroll_local_access": 1}

    with tvm.transform.PassContext(config=normalized) as ctx:
        assert normalized.keys() <= ctx.config.keys()
        options = get_tir_options(ctx.config)
        assert options["tl.enable_async_copy"] is False
        assert options["tl.UnrollLoop"]["auto_max_step"] == 64
        assert options["tl.UnrollLoop"]["unroll_local_access"] == 1


def test_explicit_kernel_pass_config_overrides_dials():
    key = "tl.enable_async_copy"
    dials = {"tir": {"enable_async_copy": True, "auto_max_step": 64, "auto_max_extent": 2}}
    explicit = {key: False, "tl.UnrollLoop": {"auto_max_extent": 1}}
    normalized = normalize_pass_configs(merge_dials(dials, explicit))

    assert normalized[key] is False
    assert normalized["tl.UnrollLoop"]["auto_max_step"] == 64
    assert normalized["tl.UnrollLoop"]["auto_max_extent"] == 1
    assert explicit["tl.UnrollLoop"] == {"auto_max_extent": 1}
    assert dials["tir"]["auto_max_extent"] == 2


def test_layout_selection_uses_compiler_defaults(monkeypatch):
    monkeypatch.delenv("TILELANG_LAYOUT_COST_MODEL", raising=False)
    config = normalize_pass_configs(None)
    assert not any(key.startswith("tl.layout_") for key in config)

    monkeypatch.setenv("TILELANG_LAYOUT_COST_MODEL", "io-aware")
    assert normalize_pass_configs(None)["tl.layout_cost_model"] == "io-aware"
    explicit = {"tl.layout_cost_model": "register-count"}
    assert normalize_pass_configs(explicit)["tl.layout_cost_model"] == "register-count"


def test_schedule_dials_reach_pass_context():
    normalized = normalize_pass_configs(merge_dials({"schedule": {"num_stages": 3}}))
    assert normalized["tl.num_stages"] == 3
    with tvm.transform.PassContext(config=normalized):
        config = tvm.transform.PassContext.current().config
        assert int(config["tl.num_stages"]) == 3
        assert get_schedule_options(config)["tl.num_stages"] == 3


def test_explicit_schedule_config_overrides_dial():
    config = {"tl.num_stages": 0}
    assert merge_dials({"schedule": {"num_stages": 3}}, config)["tl.num_stages"] == 0
    assert config == {"tl.num_stages": 0}
    normalized = normalize_pass_configs({"tl.num_stages": None})
    assert "tl.num_stages" not in normalized
    assert normalize_pass_configs(normalized) == normalized


def test_schedule_choices_round_trip_through_pass_context():
    choices = {
        "num_stages": 2,
        "coalesced_width": 8,
        "prefer_instruction": "sync",
        "gemm_warp_policy": 1,
        "pipeline_stage": (0, 0, 1),
        "pipeline_order": [1, 0, 2],
        "tile_grouping": 8,
        "synchronization": "conservative",
        "buffer_reuse": "off",
        "loop_interchange": True,
        "hoist_invariant_load": True,
        "reuse_predicate": True,
        "epilogue_fusion": True,
        "loop_fusion": True,
        "reduction_fusion": False,
        "buffer_versions": 3,
        "per_buffer_cache_policy": {"A": "evict_first", "B": "evict_last"},
    }
    explicit = {"tl.buffer_reuse": "standard", "tl.loop_fusion": False}
    normalized = normalize_pass_configs(merge_dials({"schedule": choices}, explicit))
    with tvm.transform.PassContext(config=normalized) as ctx:
        options = get_schedule_options(ctx.config)
        expected = {f"tl.{name}": value for name, value in choices.items()}
        expected["tl.pipeline_stage"] = [0, 0, 1]
        assert options == {**expected, **explicit}


def test_cache_policy_snapshot():
    policies = {"A": "evict_first", "B": "evict_last"}
    dials = {"schedule": {"per_buffer_cache_policy": policies}}
    normalized = merge_dials(dials)
    token = compile_options_cache_token(normalized)
    cache = {token: "original"}
    assert cache[compile_options_cache_token({"tl.per_buffer_cache_policy": dict(reversed(policies.items()))})] == "original"
    policies["A"] = "evict_normal"
    assert compile_options_cache_token(merge_dials(dials)) not in cache
    assert compile_options_cache_token(normalized) == token
    assert normalize_pass_configs({"tl.per_buffer_cache_policy": {}})["tl.per_buffer_cache_policy"] == {}


@pytest.mark.parametrize(
    "config",
    [
        {"tl.pipeline_stage": []},
        {"tl.pipeline_stage": [0, -1]},
        {"tl.pipeline_stage": [True]},
        {"tl.pipeline_order": [1, 1]},
        {"tl.pipeline_order": [0, 2]},
        {"tl.pipeline_order": [0], "tl.pipeline_stage": [0, 1]},
        {"tl.tile_grouping": 0},
        {"tl.tile_grouping": True},
        {"tl.synchronization": "unknown"},
        {"tl.buffer_reuse": "unknown"},
        {"tl.loop_interchange": 1},
        {"tl.hoist_invariant_load": "on"},
        {"tl.reuse_predicate": "false"},
        {"tl.epilogue_fusion": []},
        {"tl.loop_fusion": 0},
        {"tl.reduction_fusion": 1.0},
        {"tl.buffer_versions": 0},
        {"tl.buffer_versions": True},
        {"tl.buffer_versions": 2**31},
        {"tl.per_buffer_cache_policy": "evict_first"},
        {"tl.per_buffer_cache_policy": {" ": "evict_first"}},
        {"tl.per_buffer_cache_policy": {"A": "unknown"}},
    ],
)
def test_invalid_schedule_choices(config):
    with pytest.raises(ValueError, match="tl[.]"):
        normalize_pass_configs(config)


@pytest.mark.parametrize("stage, name", [("schedule", "num_stages"), ("tir", "auto_max_step"), ("ptxas", "opt-level")])
def test_dials_change_tuning_cache_identity(stage, name):
    from tilelang.autotuner.param import CompileArgs

    first = merge_dials({stage: {name: 2}})
    second = merge_dials({stage: {name: 3}})
    assert compile_options_cache_token(first) != compile_options_cache_token(second)
    assert hash(CompileArgs(target="cuda", pass_configs=first)) != hash(CompileArgs(target="cuda", pass_configs=second))
