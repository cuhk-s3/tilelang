"""Exercise AutoDial's Pipeline search without compiling a kernel or timing a GPU."""

import json
from pathlib import Path

import pytest

from tilelang.cuda.pipeline import get_default_pipeline, normalize_pipeline


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".agents/skills/autodial-tuning/scripts"


def test_pipeline_search_can_combine_edits(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pipeline import PipelineOptimizer

    optimizer = PipelineOptimizer(seed=0, schedule={})
    optimizer.observe(optimizer.default_point, 10.0)
    assert optimizer.overrides(optimizer.default_point) == {}
    default = get_default_pipeline()["optimization"]
    variants = {}
    for point in optimizer._candidate_points():
        overrides = optimizer.overrides(point)
        assert normalize_pipeline(overrides) == overrides
        if set(overrides) == {"optimization"}:
            variants[overrides["optimization"]] = point

    assert default.replace("TirSimplify,VectorizeLoop", "VectorizeLoop,TirSimplify") in variants
    assert default.replace("LoopUnswitching,", "") in variants
    assert default.replace("RemoveNoOp", "RemoveNoOp,RemoveNoOp") in variants
    assert default.replace("HoistIfThenElse", 'HoistIfThenElse(variant="basic")') in variants
    assert default.replace("VectorizeLoop", "VectorizeLoop(enable_vectorize=False)") in variants
    assert default.replace("VectorizeLoop", "Simplify,VectorizeLoop") in variants
    combined = default.replace("VectorizeLoop", "Simplify,VectorizeLoop(enable_vectorize=False)")
    optimizer.observe(variants[combined], 8.0)
    assert any(
        optimizer.overrides(point).get("optimization") == combined.replace("LoopUnswitching,", "")
        for point in optimizer._candidate_points()
    )
    assert get_default_pipeline()["optimization"] == default


@pytest.mark.parametrize("candidate_ms", [7.0, 9.0])
def test_pipeline_trials_are_isolated_and_use_frozen_dials(monkeypatch, tmp_path, candidate_ms):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    source = ROOT / "examples/gemm/example_gemm.py"
    wrapper = autodial.create_wrapper("gemm", source, root=tmp_path)
    measurements = []

    def evaluate(wrapper, config, *, repo_root, repeats, timeout):
        measurements.append(config)
        if len(measurements) == 4:
            return autodial.Evaluation("failed", [], None, "invalid combination")
        latency = 10.0 if len(measurements) == 1 else 8.0 if "pipeline" not in config else candidate_ms
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "evaluate", evaluate)
    record = autodial.tune(
        "gemm",
        wrapper,
        root=tmp_path,
        pipeline_length=3,
        buffer_names=("A", "B", "C"),
        rounds={"ptxas": 0, "tir": 1, "schedule": 0, "pipeline": 20},
        repeats=3,
        timeout=10,
        seed=0,
        pipeline_focus=("VectorizeLoop",),
    )
    phase = record["phases"]["pipeline"]
    assert len(measurements) == 23
    assert measurements[1] == measurements[2] == phase["baseline"]["config"]
    assert "pipeline" not in measurements[2]
    assert phase["baseline"]["pipeline"] == get_default_pipeline()
    assert phase["trials"][0]["status"] == "failed"
    assert any("VectorizeLoop" in key for key in phase["trials"][0]["edits"])
    best_ms = min(8.0, candidate_ms)
    assert phase["best_vs_default"]["speedup"] == 8.0 / best_ms
    assert record["best"]["speedup"] == 10.0 / best_ms
    assert record["best"]["config"] == (measurements[4] if candidate_ms < 8.0 else measurements[2])
    assert len({json.dumps(config["pipeline"], sort_keys=True) for config in measurements[3:]}) == 20
    for config in measurements[3:]:
        assert {key: value for key, value in config.items() if key != "pipeline"} == measurements[2]
    edits = [item for trial in phase["trials"] for item in trial["edits"].items()]
    assert {key.rsplit(".", 1)[1] for key, _ in edits} == {"position", "insert", "toggle", "parameter", "copies"}
    assert {value for key, value in edits if key.endswith(".copies")} == {0, 2}
