import pytest

from tilelang import tvm
from tilelang.cuda.compile_options.schedule import SCHEDULE_VALUES, get_schedule_options, schedule_cache_token
from tilelang.cuda.compile_options.tir import TIR_VALUES, get_tir_options
from tilelang.transform.pass_config import normalize_pass_configs


def test_kernel_pass_config_defaults_reach_pass_context(monkeypatch):
    monkeypatch.setitem(TIR_VALUES, "layout_cost_model", "io-aware")
    monkeypatch.setitem(TIR_VALUES, "enable_async_copy", False)
    monkeypatch.setitem(TIR_VALUES, "disable_vectorize", True)
    monkeypatch.setitem(TIR_VALUES, "enable_lower_ldgstg", True)
    monkeypatch.setitem(TIR_VALUES, "disable_loop_unswitching", False)
    monkeypatch.setitem(TIR_VALUES, "auto_max_step", 64)

    normalized = normalize_pass_configs(None)
    assert normalized["tl.layout_cost_model"] == "io-aware"
    assert normalized["tl.enable_async_copy"] is False
    assert normalized["tirx.disable_vectorize"] is True
    assert normalized["tl.enable_lower_ldgstg"] is True
    assert normalized["tl.disable_loop_unswitching"] is False
    assert normalized["tl.UnrollLoop"]["auto_max_step"] == 64

    with tvm.transform.PassContext(config=normalized) as ctx:
        assert normalized.keys() <= ctx.config.keys()
        options = get_tir_options(ctx.config)
        assert options["tl.enable_lower_ldgstg"] is True
        assert options["tl.UnrollLoop"]["auto_max_step"] == 64


def test_explicit_kernel_pass_config_overrides_managed_default(monkeypatch):
    key = "tl.enable_lower_ldgstg"
    monkeypatch.setitem(TIR_VALUES, "enable_lower_ldgstg", True)
    monkeypatch.setitem(TIR_VALUES, "auto_max_step", 64)
    monkeypatch.setitem(TIR_VALUES, "auto_max_depth", 2)

    normalized = normalize_pass_configs({key: False, "tl.UnrollLoop": {"auto_max_depth": 1}})

    assert normalized[key] is False
    assert normalized["tl.UnrollLoop"]["auto_max_step"] == 64
    assert normalized["tl.UnrollLoop"]["auto_max_depth"] == 1


def test_layout_selection_uses_compiler_defaults(monkeypatch):
    monkeypatch.delenv("TILELANG_LAYOUT_COST_MODEL", raising=False)
    config = normalize_pass_configs(None)
    assert not any(key.startswith("tl.layout_") for key in config)

    monkeypatch.setenv("TILELANG_LAYOUT_COST_MODEL", "io-aware")
    assert normalize_pass_configs(None)["tl.layout_cost_model"] == "io-aware"
    explicit = {"tl.layout_cost_model": "register-count"}
    assert normalize_pass_configs(explicit)["tl.layout_cost_model"] == "register-count"


def test_schedule_defaults_reach_pass_context(monkeypatch):
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    normalized = normalize_pass_configs(None)
    assert normalized["tl.num_stages"] == 3
    with tvm.transform.PassContext(config=normalized):
        config = tvm.transform.PassContext.current().config
        assert int(config["tl.num_stages"]) == 3
        assert get_schedule_options(config)["tl.num_stages"] == 3


def test_explicit_schedule_config_overrides_default(monkeypatch):
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    config = {"tl.num_stages": 0}
    assert normalize_pass_configs(config)["tl.num_stages"] == 0
    assert config == {"tl.num_stages": 0}
    normalized = normalize_pass_configs({"tl.num_stages": None})
    assert normalized["tl.num_stages"] == 3
    assert normalize_pass_configs(normalized) == normalized
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", None)
    normalized = normalize_pass_configs({"tl.num_stages": None})
    assert "tl.num_stages" not in normalized
    assert normalize_pass_configs(normalized) == normalized


def test_schedule_choices_round_trip_through_pass_context(monkeypatch):
    defaults = {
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
    for key, value in defaults.items():
        monkeypatch.setitem(SCHEDULE_VALUES, key, value)
    normalized = normalize_pass_configs({"tl.buffer_reuse": "standard", "tl.loop_fusion": False})
    with tvm.transform.PassContext(config=normalized) as ctx:
        options = get_schedule_options(ctx.config)
        assert options == get_schedule_options(normalized)
        assert options["tl.pipeline_stage"] == [0, 0, 1]
        assert options["tl.pipeline_order"] == [1, 0, 2]
        assert options["tl.tile_grouping"] == 8
        assert options["tl.synchronization"] == "conservative"
        assert options["tl.buffer_reuse"] == "standard"
        assert options["tl.loop_fusion"] is False
        assert options["tl.hoist_invariant_load"] is True
        assert options["tl.buffer_versions"] == 3
        assert options["tl.per_buffer_cache_policy"] == defaults["per_buffer_cache_policy"]


def test_cache_policy_snapshot(monkeypatch):
    policies = {"A": "evict_first", "B": "evict_last"}
    monkeypatch.setitem(SCHEDULE_VALUES, "per_buffer_cache_policy", policies)
    normalized = normalize_pass_configs(None)
    token = schedule_cache_token()
    cache = {token: "original"}
    assert cache[schedule_cache_token({"tl.per_buffer_cache_policy": dict(reversed(policies.items()))})] == "original"
    policies["A"] = "evict_normal"
    assert schedule_cache_token() not in cache
    assert schedule_cache_token(normalized) == token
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


def test_schedule_defaults_change_tuning_cache_identity(monkeypatch):
    from tilelang.autotuner.param import CompileArgs

    args = CompileArgs(target="cuda")
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 2)
    first = hash(args)
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    assert hash(args) != first
    assert hash(CompileArgs(target="cuda", pass_configs={"tl.num_stages": 2})) == first
