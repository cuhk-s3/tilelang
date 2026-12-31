"""Exercise AutoDial's resumable search and NCU data handling without a GPU."""

import json
import runpy
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tilelang.cuda.pipeline import get_default_pipeline, normalize_pipeline


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".agents/skills/autodial-tuning/scripts"


def _run_dial_rounds(run, *, ptxas=0, schedule=0):
    for _ in range(ptxas):
        space = {"opt-level": [0, 1, 2, 3], "force-load-cache": ["ca", "cg", "cs", "lu", "cv"]}
        run("step", "ptxas", "--space", json.dumps(space), "--reason", "compare cache policies")
    for _ in range(schedule):
        space = {"auto_max_step": list(range(0, 128, 8))}
        run("step", "schedule", "--space", json.dumps(space), "--reason", "explore unrolling")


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
        if len(measurements) == 23:
            return autodial.Evaluation("failed", [], None, "invalid combination")
        latency = 10.0 if len(measurements) == 1 else 8.0 if "pipeline" not in config else candidate_ms
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "profile", lambda *args, **kwargs: {"status": "failed", "error": "NCU unavailable"})

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=("A", "B", "C"), argv=list(args))

    with pytest.raises(ValueError, match="at least 30"):
        run("start", "--budget", "29")
    assert not measurements
    run("start", "--budget", "30")
    _run_dial_rounds(run, ptxas=10, schedule=9)
    with pytest.raises(ValueError, match="SCHEDULE: 1"):
        run("begin-pipeline", "--reason", "try to skip Schedule round ten")
    with pytest.raises(ValueError, match="reserved for SCHEDULE and Pipeline"):
        run("step", "ptxas", "--reason", "consume a reserved Schedule attempt")
    _run_dial_rounds(run, schedule=1)
    with pytest.raises(ValueError, match="reserved for Pipeline"):
        run("step", "schedule", "--reason", "try buffering")
    with pytest.raises(ValueError, match="Cannot finish"):
        run("finish", "--reason", "skip Pipeline")
    run("begin-pipeline", "--reason", "only reserved attempts remain")
    for index in range(10):
        focus = ["--focus", "VectorizeLoop"] if index == 0 else []
        record = run("step", "pipeline", "--reason", "check pass combinations", "--explore", "0", *focus)
    phase = record["phases"]["pipeline"]
    assert record["status"] == "finished" and record["used"] == 30
    assert record["phases"]["ptxas"]["rounds"] == record["phases"]["schedule"]["rounds"] == 10
    assert phase["rounds"] == 10 and phase["failed"] == 1
    assert len(measurements) == 32
    assert runpy.run_path(str(wrapper))["saved_config"]() == record["best"]["config"]
    assert all("pipeline" not in config for config in measurements[:22])
    assert phase["defaults"] == get_default_pipeline()
    control, *trials = phase["trials"]
    assert control["round"] is None and control["config"] == measurements[1]
    assert trials[0]["status"] == "failed"
    assert any("VectorizeLoop" in key for key in trials[0]["edits"])
    best_ms = min(8.0, candidate_ms)
    assert trials[1]["default_experiment"] == 21
    assert trials[1]["speedup_vs_default"] == 8.0 / candidate_ms
    assert phase["speedup"] == 8.0 / best_ms
    assert record["best"]["speedup"] == 10.0 / best_ms
    assert record["best"]["config"] == (trials[1]["config"] if candidate_ms < 8.0 else measurements[1])
    assert len({json.dumps(config["pipeline"], sort_keys=True) for config in measurements[-10:]}) == 10
    for config in measurements[-10:]:
        assert {key: value for key, value in config.items() if key != "pipeline"} == measurements[1]
    edits = [item for trial in trials for item in trial["edits"].items()]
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
    baseline = run("start", "--budget", "30")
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
    assert record["status"] == "active"
    with pytest.raises(ValueError, match="PTXAS: 8, SCHEDULE: 8"):
        run("begin-pipeline", "--reason", "premature transition")
    assert record["best"]["speedup"] == 2.0
    phases = record["phases"]
    assert phases["schedule"]["rounds"] == 2
    assert phases["schedule"]["speedup"] == pytest.approx(10 / 8 * 6 / 5)
    assert phases["ptxas"]["failed"] == 1
    assert set(phases) == {"schedule", "ptxas", "pipeline"}
    assert phases["pipeline"]["rounds"] == 0
    best = record["best"]["config"]
    assert choices.items() <= best["schedule"].items()
    assert best["schedule"]["buffer_versions"] == 4 and best["ptxas"]["maxrregcount"] == 80
    assert best["schedule"]["pipeline_stage"] is None
    assert runpy.run_path(str(wrapper))["saved_config"]() == baseline["baseline"]["config"]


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


def test_pipeline_locks_joint_winner_and_allows_extra_rounds_until_finish(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    wrapper = autodial.create_wrapper("gemm", ROOT / "examples/gemm/example_gemm.py", root=tmp_path)
    latencies = iter([10.0, 9.0, 8.0] + [9.5] * 21 + [8.2, 7.9] + [8.1] * 9 + [7.8])

    def evaluate(wrapper, config, *, repo_root, repeats, timeout):
        latency = next(latencies)
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=(), argv=list(args))

    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "profile", lambda *args, **kwargs: {"status": "ok"})
    run("start", "--budget", "40")
    with pytest.raises(ValueError, match="begin-pipeline"):
        run("step", "pipeline", "--reason", "skip the first stage")
    run("step", "ptxas", "--space", '{"maxrregcount":[80]}', "--reason", "limit registers")
    winner = run("step", "schedule", "--space", '{"buffer_versions":[3]}', "--reason", "overlap loads")["best"]
    run("step", "schedule", "--space", '{"buffer_versions":[4]}', "--reason", "more buffering")
    _run_dial_rounds(run, ptxas=8, schedule=9)
    with pytest.raises(ValueError, match="PTXAS: 1"):
        run("begin-pipeline", "--reason", "twenty combined rounds are not enough")
    _run_dial_rounds(run, ptxas=2, schedule=1)
    control = run("begin-pipeline", "--reason", "extra buffering regressed")
    phase = control["phases"]["pipeline"]
    assert control["phases"]["ptxas"]["rounds"] == 11 and control["phases"]["schedule"]["rounds"] == 12
    assert control["used"] == 23 and phase["rounds"] == 0
    assert phase["frozen_best"] == winner and phase["freeze_reason"] == "extra buffering regressed"
    assert phase["trials"][0]["round"] is None and phase["trials"][0]["config"] == winner["config"]
    assert runpy.run_path(str(wrapper))["saved_config"]() == winner["config"]
    assert run("profile")["used"] == 23
    with pytest.raises(ValueError, match="already started"):
        run("begin-pipeline", "--reason", "reset the control")
    first = run("step", "pipeline", "--reason", "low IPC")
    assert "pipeline" in first["best"]["config"]
    for stage in ("ptxas", "schedule"):
        with pytest.raises(ValueError, match="locked"):
            run("step", stage, "--reason", "revisit after a pass improvement")
    for _ in range(8):
        run("step", "pipeline", "--reason", "retry loop lowering")
    with pytest.raises(ValueError, match="PIPELINE: 1"):
        run("finish", "--reason", "plateau")
    assert run("status")["status"] == "active"
    minimum = run("step", "pipeline", "--focus", "StorageRewrite", "--reason", "review memory stalls")
    assert minimum["status"] == "active" and minimum["phases"]["pipeline"]["rounds"] == 10
    extra = run("step", "pipeline", "--focus", "UnrollLoop", "--reason", "low IPC persists")
    assert extra["best"]["latency_ms"] == 7.8
    final = run("finish", "--reason", "remaining gains within noise")
    assert final["status"] == "finished" and final["used"] == 34
    assert final["phases"]["pipeline"]["frozen_best"] == winner
    trials = final["phases"]["pipeline"]["trials"][1:]
    assert [trial["round"] for trial in trials] == list(range(1, 12))
    for trial in trials:
        assert trial["default_ms"] == 8.2 and trial["default_experiment"] == 24
        assert trial["config"] == {**winner["config"], "pipeline": trial["config"]["pipeline"]}
    assert runpy.run_path(str(wrapper))["saved_config"]() == extra["best"]["config"]
    for stage in ("ptxas", "schedule", "pipeline"):
        with pytest.raises(ValueError, match="finished"):
            run("step", stage, "--reason", "use leftover budget")


def test_failed_control_does_not_block_reserved_pipeline_rounds(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    wrapper = autodial.create_wrapper("gemm", ROOT / "examples/gemm/example_gemm.py", root=tmp_path)
    latencies = iter([10.0, 9.0] + [10.0] * 19 + [None] + [11.0] * 10)

    def evaluate(wrapper, config, *, repo_root, repeats, timeout):
        latency = next(latencies)
        if latency is None:
            return autodial.Evaluation("failed", [], None, "default failed")
        return autodial.Evaluation("ok", [latency] * repeats, latency)

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=(), argv=list(args))

    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "profile", lambda *args, **kwargs: {"status": "ok"})
    run("start", "--budget", "30")
    winner = run("step", "ptxas", "--space", '{"maxrregcount":[80]}', "--reason", "limit registers")["best"]
    _run_dial_rounds(run, ptxas=9, schedule=10)
    control = run("begin-pipeline", "--reason", "measure matching default")
    assert control["phases"]["pipeline"]["trials"][-1]["status"] == "failed"
    for _ in range(10):
        final = run("step", "pipeline", "--reason", "use validated default")
    pipeline = final["phases"]["pipeline"]
    assert pipeline["rounds"] == 10 and pipeline["failed"] == 0
    assert pipeline["trials"][-1]["default_experiment"] == 1
    assert pipeline["trials"][-1]["config"]["ptxas"]["maxrregcount"] == 80
    assert final["status"] == "finished" and final["used"] == 30 and final["best"] == winner


def test_pipeline_lock_survives_interrupted_control(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import autodial

    wrapper = autodial.create_wrapper("gemm", ROOT / "examples/gemm/example_gemm.py", root=tmp_path)

    def run(*args):
        return autodial.tune("gemm", wrapper, root=tmp_path, pipeline_length=3, buffer_names=(), argv=list(args))

    evaluate = MagicMock(
        side_effect=[
            autodial.Evaluation("ok", [10.0], 10.0),
            autodial.Evaluation("ok", [8.0], 8.0),
            *[autodial.Evaluation("ok", [9.0], 9.0)] * 19,
            KeyboardInterrupt,
            autodial.Evaluation("ok", [8.1], 8.1),
        ]
    )
    monkeypatch.setattr(autodial, "evaluate", evaluate)
    monkeypatch.setattr(autodial, "hardware_info", lambda: {})
    monkeypatch.setattr(autodial, "profile", lambda *args, **kwargs: {"status": "ok"})
    run("start", "--repeats", "1")
    winner = run("step", "schedule", "--space", '{"buffer_versions":[3]}', "--reason", "overlap loads")["best"]
    _run_dial_rounds(run, ptxas=10, schedule=9)
    with pytest.raises(KeyboardInterrupt):
        run("begin-pipeline", "--reason", "buffering gains saturated")
    assert runpy.run_path(str(wrapper))["saved_config"]() == winner["config"]
    assert run("status")["phases"]["pipeline"]["frozen_best"] == winner
    with pytest.raises(ValueError, match="locked"):
        run("step", "ptxas", "--reason", "change locked dials")
    with pytest.raises(ValueError, match="begin-pipeline"):
        run("step", "pipeline", "--reason", "skip control")
    resumed = run("begin-pipeline", "--reason", "resume control")
    assert resumed["used"] == 20 and resumed["phases"]["pipeline"]["rounds"] == 0
    assert resumed["phases"]["pipeline"]["trials"][0]["config"] == winner["config"]
