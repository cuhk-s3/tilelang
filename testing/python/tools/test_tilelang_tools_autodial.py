"""Exercise AutoDial's resumable search and NCU data handling without a GPU."""

import json
import runpy
from pathlib import Path
from unittest.mock import MagicMock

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
        if len(measurements) == 3:
            return autodial.Evaluation("failed", [], None, "invalid combination")
        latency = 10.0 if len(measurements) == 1 else 8.0 if "pipeline" not in config else candidate_ms
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "profile", lambda *args, **kwargs: {"status": "failed", "error": "NCU unavailable"})

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=("A", "B", "C"), argv=list(args))

    run("start", "--budget", "21")
    run("step", "ptxas", "--reason", "try compiler flags")
    for index in range(20):
        focus = ["--focus", "VectorizeLoop"] if index == 0 else []
        record = run("step", "pipeline", "--reason", "check pass combinations", "--explore", "0", *focus)
    phase = record["phases"]["pipeline"]
    assert len(measurements) == 22
    assert "pipeline" not in measurements[1]
    assert phase["defaults"] == get_default_pipeline()
    assert phase["trials"][0]["status"] == "failed"
    assert any("VectorizeLoop" in key for key in phase["trials"][0]["edits"])
    best_ms = min(8.0, candidate_ms)
    assert phase["trials"][1]["default_experiment"] == 1
    assert phase["trials"][1]["speedup_vs_default"] == 8.0 / candidate_ms
    assert phase["speedup"] == 8.0 / best_ms
    assert record["best"]["speedup"] == 10.0 / best_ms
    assert record["best"]["config"] == (measurements[3] if candidate_ms < 8.0 else measurements[1])
    assert len({json.dumps(config["pipeline"], sort_keys=True) for config in measurements[2:]}) == 20
    for config in measurements[2:]:
        assert {key: value for key, value in config.items() if key != "pipeline"} == measurements[1]
    edits = [item for trial in phase["trials"] for item in trial["edits"].items()]
    assert {key.rsplit(".", 1)[1] for key, _ in edits} == {"position", "insert", "toggle", "parameter", "copies"}
    assert {value for key, value in edits if key.endswith(".copies")} == {0, 2}


def test_agent_revisits_dials_profiles_only_valid_trials_and_respects_budget(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    wrapper = autodial.create_wrapper("gemm", ROOT / "examples/gemm/example_gemm.py", root=tmp_path)
    latencies = iter([10.0, 8.0, None, 6.0, 5.0])
    profiles = []

    def evaluate(wrapper, config, *, repo_root, repeats, timeout):
        latency = next(latencies)
        if latency is None:
            return autodial.Evaluation("failed", [], None, "assert_close failed")
        return autodial.Evaluation("ok", [latency] * repeats, latency, kernels=["matmul_kernel"])

    def profile(wrapper, measurement, *, repo_root, kernel, timeout):
        profiles.append(measurement["experiment"])
        return {"status": "ok", "launch": {"Kernel Name": "matmul_kernel"}}

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=(), argv=list(args))

    def step(stage, space, *args):
        return run("step", stage, "--space", json.dumps(space), "--reason", "check occupancy", *args)

    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "profile", profile)
    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    baseline = run("start", "--budget", "4")
    assert baseline["used"] == 0 and profiles == [0]
    assert set(baseline["baseline"]["config"]) == {"ptxas", "schedule"}
    assert baseline["baseline"]["runs_ms"] == [10.0] * 3
    choices = {
        "auto_max_step": 48,
        "auto_max_extent": 0,
        "unroll_local_access": True,
        "layout_cost_model": "io-aware",
        "enable_async_copy": False,
    }
    assert all(baseline["baseline"]["config"]["schedule"][name] is None for name in choices)
    with pytest.raises(ValueError, match="pipeline_order"):
        step("schedule", {"pipeline_order": [[0, 1]]})
    with pytest.raises(ValueError, match="auto_max_step"):
        step("schedule", {"auto_max_step": [True]})
    with pytest.raises(ValueError, match="num_stages"):
        step("schedule", {"num_stages": [2]})
    step("schedule", {name: [value] for name, value in {"buffer_versions": 3, **choices}.items()})
    step("ptxas", {"maxrregcount": [64]})
    with pytest.raises(ValueError, match="unsuccessful"):
        run("profile")
    with pytest.raises(RuntimeError, match="exhausted"):
        step("ptxas", {"maxrregcount": [64]})
    step("ptxas", {"maxrregcount": [80]}, "--no-profile")
    assert profiles == [0, 1]
    run("profile")
    record = step("schedule", {"buffer_versions": [3, 4]})
    assert profiles == [0, 1, 3, 4]
    assert record["status"] == "finished"
    with pytest.raises(ValueError, match="finished"):
        step("schedule", {"buffer_versions": [2]})
    assert record["best"]["speedup"] == 2.0
    phases = record["phases"]
    assert phases["schedule"]["rounds"] == 2
    assert phases["schedule"]["speedup"] == pytest.approx(10 / 8 * 6 / 5)
    assert phases["ptxas"]["failed"] == 1
    assert set(phases) == {"schedule", "ptxas", "pipeline"}
    assert phases["pipeline"]["rounds"] == 0
    saved = runpy.run_path(str(wrapper))["saved_config"]()
    assert saved == record["best"]["config"]
    assert choices.items() <= saved["schedule"].items()
    assert saved["schedule"]["buffer_versions"] == 4 and saved["ptxas"]["maxrregcount"] == 80
    assert saved["schedule"]["pipeline_stage"] is None


def test_ncu_details_match_one_exact_launch_and_keep_body_metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import ncu

    header = '==PROF== Connected\n"ID","Kernel Name","Section Name","Body Item Label","Metric Name","Metric Unit","Metric Value"\n'
    csv = header + '"0","gemm_kernel","Warp State Statistics","All","Stall Wait","cycle","1,024"\n'
    csv += '"0","gemm_kernel","Warp State Statistics","Active","Stall Wait","cycle","n/a"\n'
    result = ncu.parse_csv(csv, "gemm_kernel")
    assert result["status"] == "partial" and "LaunchStats" in result["missing"]
    assert result["sections"]["WarpStateStats"] == [
        {"name": "Stall Wait", "value": 1024, "unit": "cycle", "body": "All"},
        {"name": "Stall Wait", "value": None, "unit": "cycle", "body": "Active"},
    ]
    with pytest.raises(ValueError, match="one launch"):
        ncu.parse_csv(csv, "gemm")
    with pytest.raises(ValueError, match="one launch"):
        ncu.parse_csv(csv + '"1","gemm_kernel","Occupancy","","Achieved Occupancy","%","17.5"\n', "gemm_kernel")
    with pytest.raises(ValueError, match="ERR_NVGPUCTRPERM"):
        ncu.parse_csv("==ERROR== ERR_NVGPUCTRPERM", "gemm_kernel")


def test_ncu_requires_unambiguous_symbol_and_replays_the_validated_config(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import ncu

    measurement = {"status": "ok", "kernels": ["flash_bwd_prep_kernel", "flash_bwd_kernel"], "config": {"schedule": {"buffer_versions": 3}}}
    wrapper = tmp_path / "auto_flash.py"
    popen = MagicMock()
    monkeypatch.setattr(ncu.subprocess, "Popen", popen)
    result = ncu.profile(wrapper, measurement, repo_root=tmp_path, kernel=None, timeout=10)
    assert result["status"] == "failed" and "--kernel" in result["error"]
    popen.assert_not_called()

    def launch(cmd, **kwargs):
        assert cmd[cmd.index("--kernel-name") + 1] == "flash_bwd_kernel"
        assert cmd[cmd.index("--launch-count") + 1] == "1"
        assert cmd[cmd.index("--nvtx-include") + 1].endswith("/")
        assert json.loads(Path(cmd[-1]).read_text()) == measurement["config"]
        sections = [cmd[index + 1] for index, flag in enumerate(cmd) if flag == "--section"]
        assert len(sections) == 7
        report = Path(cmd[cmd.index("--log-file") + 1])
        report.write_text(
            "ID,Kernel Name,Section Name,Metric Name,Metric Unit,Metric Value\n"
            + "".join(f"0,flash_bwd_kernel,{ncu.SECTIONS[name]},Value,%,42.1\n" for name in sections)
        )
        process = MagicMock(returncode=0)
        process.communicate.return_value = ("unrelated output", None)
        process.__enter__.return_value = process
        return process

    popen.side_effect = launch
    result = ncu.profile(wrapper, measurement, repo_root=tmp_path, kernel="flash_bwd_kernel", timeout=10)
    assert result["status"] == "ok" and not result["missing"]
    popen.assert_called_once()


def test_pipeline_revisit_after_dial_change_and_early_finish(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    wrapper = autodial.create_wrapper("gemm", ROOT / "examples/gemm/example_gemm.py", root=tmp_path)
    latencies = iter([10.0, 9.0, 8.0, 9.5, 8.1])

    def evaluate(wrapper, config, *, repo_root, repeats, timeout):
        latency = next(latencies)
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=(), argv=list(args))

    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    run("start")
    first = run("step", "pipeline", "--reason", "low IPC")
    winner = run("step", "ptxas", "--space", '{"maxrregcount":[80]}', "--reason", "limit registers")["best"]
    assert first["best"]["config"]["pipeline"] == winner["config"]["pipeline"]
    run("step", "pipeline", "--reason", "compare default passes at the new register limit")
    run("step", "pipeline", "--reason", "retry loop lowering")
    final = run("finish", "--reason", "plateau")
    trials = final["phases"]["pipeline"]["trials"]
    assert "pipeline" not in trials[1]["config"] and trials[1]["config"]["ptxas"]["maxrregcount"] == 80
    assert trials[2]["default_ms"] == 9.5 and trials[2]["config"] != winner["config"]
    assert final["stop_reason"] == "plateau" and final["used"] == 4
    assert runpy.run_path(str(wrapper))["saved_config"]() == winner["config"]
