"""Generate agent-directed, resumable Bayesian tuning wrappers for TileLang CUDA examples."""

from __future__ import annotations

import argparse
import ast
import json
import math
import pprint
import random
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

from bayes import BayesianOptimizer, Dimension
from ncu import profile
from runner import Evaluation, check_environment, evaluate, hardware_info


PTXAS_NAMES = (
    "register-usage-level",
    "force-load-cache",
    "force-store-cache",
    "opt-level",
    "maxrregcount",
)
SCHEDULE_NAMES = (
    "coalesced_width",
    "prefer_instruction",
    "gemm_warp_policy",
    "pipeline_stage",
    "pipeline_order",
    "tile_grouping",
    "synchronization",
    "buffer_reuse",
    "loop_interchange",
    "hoist_invariant_load",
    "reuse_predicate",
    "epilogue_fusion",
    "loop_fusion",
    "reduction_fusion",
    "buffer_versions",
    "per_buffer_cache_policy",
    "auto_max_step",
    "auto_max_extent",
    "unroll_local_access",
    "layout_cost_model",
    "enable_async_copy",
)
DIAL_STAGES = ("ptxas", "schedule")
STAGES = (*DIAL_STAGES, "pipeline")
MIN_ROUNDS = 10
MIN_BUDGET = len(STAGES) * MIN_ROUNDS
KNOWN_SOURCES = {
    "flash_attention": "examples/flash_attention/example_gqa_bwd.py",
    "gemm": "examples/gemm/example_gemm.py",
}
KNOWN_PIPELINE_LENGTHS = {"flash_attention": 17, "gemm": 3}
KNOWN_BUFFER_NAMES = {
    "flash_attention": ("Q", "dO", "K", "V", "lse", "Delta"),
    "gemm": ("A", "B", "C"),
}
OPERATOR_ALIASES = {
    "flashattention": "flash_attention",
    "flash_attn": "flash_attention",
}


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "tilelang/cuda/compile_options/ptxas.py").is_file():
            return parent
    raise RuntimeError("Could not locate the TileLang repository root")


def empty_config() -> dict[str, dict[str, Any]]:
    return {
        "ptxas": dict.fromkeys(PTXAS_NAMES),
        "schedule": dict.fromkeys(SCHEDULE_NAMES),
    }


def _operator_name(operator: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", operator).strip("_").lower().replace("-", "_")
    if not value:
        raise ValueError("operator must contain at least one alphanumeric character")
    return OPERATOR_ALIASES.get(value, value)


def _find_source(operator: str, root: Path, source: str | None) -> Path:
    if source:
        path = (root / source).resolve() if not Path(source).is_absolute() else Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Operator source does not exist: {path}")
        return path
    known = KNOWN_SOURCES.get(operator)
    if known:
        return (root / known).resolve()
    candidates = [
        path
        for path in sorted((root / "examples").glob("**/*.py"))
        if operator in path.stem.lower() and "autodial" not in path.parts and "test_" not in path.name
    ]
    if not candidates:
        raise FileNotFoundError(f"Could not discover an example source for {operator!r}; pass --source")
    return candidates[0]


def _entrypoint(source: Path) -> str:
    tree = ast.parse(source.read_text(), filename=str(source))
    functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if "run_benchmark" in functions:
        return "run_benchmark"
    if "main" in functions:
        return "main"
    raise ValueError(f"{source} has neither run_benchmark nor main")


def _infer_pipeline_length(operator: str, source: Path) -> int:
    if operator in KNOWN_PIPELINE_LENGTHS:
        return KNOWN_PIPELINE_LENGTHS[operator]
    tree = ast.parse(source.read_text(), filename=str(source))
    lengths = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
            continue
        call = node.iter.func
        if isinstance(call, ast.Attribute) and call.attr == "Pipelined":
            lengths.append(max(1, len(node.body)))
    return max(lengths, default=1)


def _literal_config(config: dict[str, dict[str, Any]]) -> str:
    return pprint.pformat(config, sort_dicts=False, width=120)


def create_wrapper(
    operator: str,
    source: Path,
    *,
    root: Path,
    entrypoint: str | None = None,
    pipeline_length: int | None = None,
    buffer_names: tuple[str, ...] = (),
) -> Path:
    operator = _operator_name(operator)
    output = root / "examples/autodial" / f"auto_{operator}.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    source_value = str(source.relative_to(root)) if source.is_relative_to(root) else str(source)
    selected_entrypoint = entrypoint or _entrypoint(source)
    selected_pipeline_length = _infer_pipeline_length(operator, source) if pipeline_length is None else pipeline_length
    selected_buffers = buffer_names or KNOWN_BUFFER_NAMES.get(operator, ())
    if selected_pipeline_length < 1:
        raise ValueError("pipeline_length must be positive")
    config_text = textwrap.indent("config = " + _literal_config(empty_config()), "    ")
    wrapper = f'''"""AutoDial wrapper for {source_value}."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / {source_value!r}).resolve()
OPERATOR = {operator!r}
ENTRYPOINT = {selected_entrypoint!r}
PIPELINE_LENGTH = {selected_pipeline_length}
BUFFER_NAMES = {tuple(selected_buffers)!r}


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
{config_text}
    # AUTODIAL_CONFIG_END
    return config


def _load_source():
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(1, str(SOURCE_FILE.parent))
    spec = importlib.util.spec_from_file_location(f"autodial_source_{{SOURCE_FILE.stem}}", SOURCE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load operator source: {{SOURCE_FILE}}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(dials=None):
    function = getattr(_load_source(), ENTRYPOINT)
    return function(dials=saved_config() if dials is None else dials)


def _run_tuning():
    from autodial import tune

    tune(
        OPERATOR,
        Path(__file__).resolve(),
        root=REPO_ROOT,
        pipeline_length=PIPELINE_LENGTH,
        buffer_names=BUFFER_NAMES,
    )


if __name__ == "__main__":
    _run_tuning()
'''
    output.write_text(wrapper)
    return output


def _sequence_values(length: int, *, seed: int, count: int = 128) -> list[list[int]]:
    rng = random.Random(seed)
    values = [[0] * length]
    seen = {tuple(values[0])}
    for _ in range(count * 4):
        candidate = [rng.randrange(4) for _ in range(length)]
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            values.append(candidate)
        if len(values) >= count:
            break
    return values


def _permutations(length: int, *, seed: int, count: int = 128) -> list[list[int]]:
    rng = random.Random(seed)
    values = [list(range(length))]
    seen = {tuple(values[0])}
    for _ in range(count * 4):
        candidate = list(range(length))
        rng.shuffle(candidate)
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            values.append(candidate)
        if len(values) >= count:
            break
    return values


def _cache_policy_values(buffer_names: tuple[str, ...], *, seed: int, count: int = 128) -> list[dict[str, str]]:
    if not buffer_names:
        return [{}]
    rng = random.Random(seed)
    policies = ("evict_normal", "evict_first", "evict_last")
    values = [{name: "evict_normal" for name in buffer_names}]
    values.extend({name: "evict_first" for name in buffer_names} for _ in [0])
    values.extend({name: "evict_last" for name in buffer_names} for _ in [0])
    seen = {json.dumps(value, sort_keys=True) for value in values}
    for _ in range(count * 4):
        candidate = {name: rng.choice(policies) for name in buffer_names}
        key = json.dumps(candidate, sort_keys=True)
        if key not in seen:
            seen.add(key)
            values.append(candidate)
        if len(values) >= count:
            break
    return values


def _dimensions(stage: str, pipeline_length: int, buffer_names: tuple[str, ...], seed: int) -> list[Dimension]:
    if stage == "ptxas":
        return [
            Dimension("register-usage-level", tuple(range(0, 11))),
            Dimension("force-load-cache", ("ca", "cg", "cs", "lu", "cv")),
            Dimension("force-store-cache", ("wb", "cg", "cs", "wt")),
            Dimension("opt-level", (0, 1, 2, 3)),
            Dimension("maxrregcount", tuple(list(range(16, 256, 8)) + [255])),
        ]
    if stage != "schedule":
        raise ValueError(f"Unknown tuning stage: {stage}")
    return [
        Dimension("coalesced_width", (1, 2, 4, 8, 16, 32)),
        Dimension("prefer_instruction", ("sync", "cp_async", "tma")),
        Dimension("gemm_warp_policy", (0, 1, 2)),
        Dimension("pipeline_stage", tuple(_sequence_values(pipeline_length, seed=seed + 1))),
        Dimension("pipeline_order", tuple(_permutations(pipeline_length, seed=seed + 2))),
        Dimension("tile_grouping", (1, 2, 4, 8)),
        Dimension("synchronization", ("auto", "conservative", "deduplicate")),
        Dimension("buffer_reuse", ("off", "standard", "aggressive")),
        Dimension("loop_interchange", (False, True)),
        Dimension("hoist_invariant_load", (False, True)),
        Dimension("reuse_predicate", (False, True)),
        Dimension("epilogue_fusion", (False, True)),
        Dimension("loop_fusion", (False, True)),
        Dimension("reduction_fusion", (False, True)),
        Dimension("buffer_versions", (1, 2, 3, 4)),
        Dimension("per_buffer_cache_policy", tuple(_cache_policy_values(buffer_names, seed=seed + 3))),
        Dimension("auto_max_step", (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)),
        Dimension("auto_max_extent", (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)),
        Dimension("unroll_local_access", (False, True)),
        Dimension("layout_cost_model", ("register-count", "io-aware")),
        Dimension("enable_async_copy", (False, True)),
    ]


def _search_space(stage, settings, space):
    dimensions = _dimensions(stage, settings["pipeline_length"], tuple(settings["buffer_names"]), settings["seed"])
    if space is None:
        return dimensions
    if not isinstance(space, dict) or not space:
        raise ValueError("--space must be a nonempty JSON object of dial names to value lists")
    defaults = {dimension.name: dimension.values for dimension in dimensions}
    result = []
    for name, values in space.items():
        if name not in defaults or not isinstance(values, list) or not values:
            raise ValueError(f"Expected a nonempty list for a known {stage} dial: {name}")
        for value in values:
            if name in ("pipeline_stage", "pipeline_order"):
                valid = isinstance(value, list) and len(value) == settings["pipeline_length"]
            elif name == "per_buffer_cache_policy":
                valid = isinstance(value, dict)
            elif name == "maxrregcount":
                valid = type(value) is int and 1 <= value <= 255
            elif name in ("auto_max_step", "auto_max_extent"):
                valid = type(value) is int and 0 <= value < 2**31
            else:
                valid = any(type(value) is type(option) and value == option for option in defaults[name])
            if not valid:
                raise ValueError(f"Invalid {stage}.{name} choice: {value!r}")
            if name in ("pipeline_stage", "pipeline_order", "per_buffer_cache_policy"):
                _validate_config({stage: {name: value}})
        result.append(Dimension(name, tuple(values)))
    return result


def _validate_config(config: dict[str, dict[str, Any]]) -> None:
    from tilelang.cuda.compile_options import merge_dials, ptxas, schedule

    schedule_names = {name for names in schedule.SCHEDULE_OPTIONS.values() for name in (names if isinstance(names, tuple) else (names,))}
    if set(ptxas.PTXAS_OPTIONS.values()) != set(PTXAS_NAMES) or schedule_names != set(SCHEDULE_NAMES):
        raise RuntimeError("TileLang compile-option schemas no longer match AutoDial")
    merged = merge_dials(config)
    ptxas.get_ptxas_options(merged)


def _save_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def _write_back_config(wrapper: Path, config: dict[str, dict[str, Any]]) -> None:
    content = wrapper.read_text()
    pattern = re.compile(r"(?ms)^([ ]*)# AUTODIAL_CONFIG_START\n.*?^\1# AUTODIAL_CONFIG_END")
    replacement = "# AUTODIAL_CONFIG_START\nconfig = " + _literal_config(config) + "\n# AUTODIAL_CONFIG_END"
    updated, count = pattern.subn(lambda match: textwrap.indent(replacement, match[1]), content, count=1)
    if count != 1:
        raise ValueError(f"Could not find the generated config block in {wrapper}")
    wrapper.write_text(updated)


def _history(record):
    trials = [trial for phase in record["phases"].values() for trial in phase["trials"]]
    return [record["baseline"], *sorted(trials, key=lambda trial: trial["experiment"])]


def _count_attempts(record):
    """Rebuild per-group progress from attempted candidates, excluding default controls."""
    for phase in record["phases"].values():
        phase["rounds"] = phase["failed"] = 0
        for trial in phase["trials"]:
            if "default_pipeline" in trial:
                trial["round"] = None
                continue
            phase["rounds"] += 1
            phase["failed"] += int(trial["status"] != "ok")
            trial["round"] = phase["rounds"]
    record["used"] = sum(phase["rounds"] for phase in record["phases"].values())


def _pending_rounds(record, stages=STAGES):
    pending = {}
    for stage in stages:
        remaining = MIN_ROUNDS - record["phases"][stage]["rounds"]
        if remaining > 0:
            pending[stage] = remaining
    return pending


def _format_pending(pending):
    return ", ".join(f"{stage.upper()}: {count}" for stage, count in pending.items())


def _require_rounds(record, action, stages=STAGES):
    pending = _pending_rounds(record, stages)
    if pending:
        raise ValueError(f"Cannot {action}: each group needs at least {MIN_ROUNDS} rounds; remaining: {_format_pending(pending)}")


def _observe(optimizer, point, measurement, best_ms):
    cost = measurement["mean_ms"] if measurement["status"] == "ok" else best_ms * 1000.0 + 1.0
    optimizer.observe(point, cost)


def _begin_pipeline(record, wrapper, path, reason):
    """Checkpoint the first-stage winner before measuring its default Pipeline."""
    from tilelang.cuda.pipeline import get_default_pipeline

    phase = record["phases"]["pipeline"]
    if phase["trials"]:
        raise ValueError("Pipeline already started; PTXAS and Schedule are locked")
    if "frozen_best" not in phase:
        phase["frozen_best"] = record["best"]
        phase["freeze_reason"] = reason
        _save_record(path, record)
    fixed = phase["frozen_best"]["config"]
    _write_back_config(wrapper, fixed)
    return fixed, {"default_pipeline": get_default_pipeline()}


def _pipeline_candidate(record, seed, args):
    """Rebuild the GP from the matched control and edits at the frozen first-stage winner."""
    from pipeline import PipelineOptimizer

    if args.space is not None:
        raise ValueError("Use --focus rather than --space for Pipeline")
    phase = record["phases"]["pipeline"]
    frozen = phase["frozen_best"]
    fixed = frozen["config"]
    control = phase["trials"][0]
    if control["status"] == "ok":
        default_ms, default_experiment = control["mean_ms"], control["experiment"]
    else:
        default_ms, default_experiment = frozen["latency_ms"], frozen["experiment"]
    optimizer = PipelineOptimizer(seed=seed, schedule=fixed["schedule"], focus=tuple(args.focus))
    optimizer.observe(optimizer.default_point, default_ms)
    phase["defaults"] = optimizer.defaults
    for item in phase["trials"][1:]:
        _observe(optimizer, {**optimizer.default_point, **item["pipeline_point"]}, item, record["best"]["latency_ms"])
    point = optimizer.suggest(exploration=args.explore)
    return {**fixed, "pipeline": optimizer.overrides(point)}, {
        "edits": optimizer.changes(point),
        "pipeline_point": {name: value for name, value in point.items() if value != optimizer.default_point[name]},
        "default_experiment": default_experiment,
        "default_ms": default_ms,
    }


def _candidate(record, args, history):
    settings = record["settings"]
    seed = settings["seed"] + len(history)
    stage = args.stage
    if stage == "pipeline":
        return _pipeline_candidate(record, seed, args)
    if args.focus:
        raise ValueError("--focus is only available for Pipeline")
    dimensions = _search_space(stage, settings, args.space)
    optimizer = BayesianOptimizer(dimensions, seed=seed)
    fixed = record["best"]["config"]
    for item in history:
        config = item["config"]
        point = {dial.name: config[stage].get(dial.name) for dial in dimensions}
        if config != {**fixed, stage: {**fixed[stage], **point}}:
            continue
        if all(point[dial.name] in dial.values for dial in dimensions):
            _observe(optimizer, point, item, record["best"]["latency_ms"])
    point = optimizer.suggest(exploration=args.explore)
    return {**fixed, stage: {**fixed[stage], **point}}, {"point": point}


def _measure(wrapper, root, settings, config):
    try:
        _validate_config(config)
        result = evaluate(wrapper, config, repo_root=root, repeats=settings["repeats"], timeout=settings["timeout"])
    except Exception as exc:
        result = Evaluation("failed", [], None, str(exc))
    return {"config": config, **result.as_dict()}


def _step(record, args, wrapper, root, path):
    pipeline = record["phases"]["pipeline"]
    pending = _pending_rounds(record)
    available = record["settings"]["budget"] - record["used"]
    required = sum(pending.values())
    if available < required:
        raise ValueError("Insufficient budget for required search rounds; back up the result before using start --restart")
    if not available:
        raise ValueError("Candidate budget exhausted; use finish")
    if args.stage != "pipeline":
        if "frozen_best" in pipeline:
            raise ValueError("PTXAS and Schedule are locked; only step pipeline is allowed")
        if available == required and args.stage not in pending:
            reserved = [stage.upper() if stage != "pipeline" else "Pipeline" for stage in pending]
            raise ValueError(f"The last {required} attempts are reserved for {' and '.join(reserved)}")
    history = _history(record)
    if args.action == "begin-pipeline":
        _require_rounds(record, args.action, DIAL_STAGES)
        candidate, details = _begin_pipeline(record, wrapper, path, args.reason)
        decision = {"reason": args.reason}
    else:
        if args.stage == "pipeline" and not pipeline["trials"]:
            raise ValueError("Use begin-pipeline to lock PTXAS and Schedule and measure the default Pipeline first")
        if not 0 <= args.explore <= 1:
            raise ValueError("--explore must be between 0 and 1")
        candidate, details = _candidate(record, args, history)
        decision = {key: getattr(args, key) for key in ("reason", "space", "focus", "explore")}
    phase = record["phases"][args.stage]
    previous = record["best"]["latency_ms"]
    trial = {
        "experiment": len(history),
        "round": None if "default_pipeline" in details else phase["rounds"] + 1,
        "stage": args.stage,
        "decision": decision,
        "best_before_ms": previous,
        **details,
        **_measure(wrapper, root, record["settings"], candidate),
    }
    valid = trial["status"] == "ok"
    if "default_ms" in trial:
        trial["speedup_vs_default"] = trial["default_ms"] / trial["mean_ms"] if valid else None
    trial["improved"] = valid and trial["mean_ms"] < previous
    if trial["improved"]:
        record["best"] = {
            "config": candidate,
            "latency_ms": trial["mean_ms"],
            "speedup": record["baseline"]["mean_ms"] / trial["mean_ms"],
            "experiment": trial["experiment"],
        }
    trial["historical_best_ms"] = record["best"]["latency_ms"]
    trial["speedup"] = record["best"]["speedup"]
    phase["trials"].append(trial)
    if trial["round"] is not None:
        phase["rounds"] += 1
        phase["failed"] += int(not valid)
        record["used"] += 1
    phase["speedup"] *= previous / trial["historical_best_ms"]
    phase["latency_reduction_pct"] = 100 * (1 - 1 / phase["speedup"])
    return trial


def _print_summary(record):
    last = _history(record)[-1]
    print(f"{record['status']}: {record['used']}/{record['settings']['budget']} candidates; {record['result_path']}")
    if record["status"] == "active":
        pipeline = record["phases"]["pipeline"]
        if "frozen_best" in pipeline:
            print(f"Stage 2: PTXAS and Schedule locked at #{pipeline['frozen_best']['experiment']}")
            if not pipeline["trials"]:
                print("Resume with begin-pipeline to measure the default Pipeline")
            elif pipeline["rounds"] >= MIN_ROUNDS:
                print("Pipeline minimum met: continue exploring within budget or use finish --reason ...")
        elif pipeline["trials"]:
            print("Legacy Pipeline history without a frozen first-stage winner; cannot resume")
        else:
            pending = _pending_rounds(record, DIAL_STAGES)
            if pending:
                print(f"Stage 1: at least {MIN_ROUNDS} rounds each for PTXAS and Schedule; remaining: {_format_pending(pending)}")
            else:
                print("Stage 1 minimums met: continue exploring within budget or use begin-pipeline")
        print(f"Pipeline: {pipeline['rounds']} search rounds (minimum {MIN_ROUNDS})")
    if "default_pipeline" in last:
        print("Default Pipeline control: no search round or candidate budget used")
    print(f"Last: {last['stage']} #{last['experiment']} {last['status']} {last['runs_ms']} ms; mean: {last['mean_ms']} ms")
    print(f"JIT kernels: {last['kernels']}; NCU target: {record['kernel']}")
    if last["error"]:
        print(last["error"])
    if "point" in last or "edits" in last:
        print(json.dumps(last.get("point", last.get("edits"))))
    ncu = last.get("ncu", {})
    print("NCU:", ncu.get("status", "not collected"), ncu.get("error", ""), ncu.get("missing", ""))
    for section, metrics in ncu.get("sections", {}).items():
        print(section, ", ".join(f"{metric['name']}={metric['value']}{metric['unit']}" for metric in metrics if "body" not in metric))
    if not record.get("best"):
        return
    print("\n| Group | Trials | Failed | Speedup | Latency reduction |")
    print("|---|---:|---:|---:|---:|")
    for stage, phase in record["phases"].items():
        print(
            f"| {stage.upper()} | {phase['rounds']} | {phase['failed']} | {phase['speedup']:.4f}x | {phase['latency_reduction_pct']:.2f}% |"
        )
    best = record["best"]
    print(f"Total: {record['baseline']['mean_ms']:.6f} -> {best['latency_ms']:.6f} ms ({best['speedup']:.4f}x), best #{best['experiment']}")
    if record["status"] == "finished":
        print(record["stop_reason"])
        print(json.dumps(best["config"], indent=2))


def _arguments(argv):
    parser = argparse.ArgumentParser(description="Run one agent-directed AutoDial action and save its result.")
    actions = parser.add_subparsers(dest="action")
    start = actions.add_parser("start", help="measure and profile all-default dials")
    start.add_argument(
        "--budget",
        type=int,
        default=100,
        help=f"candidate ceiling including failures (minimum {MIN_BUDGET}, at least {MIN_ROUNDS} per group)",
    )
    start.add_argument("--repeats", type=int, default=3)
    start.add_argument("--timeout", type=float, default=300.0)
    start.add_argument("--seed", type=int, default=0)
    start.add_argument("--kernel", help="exact CUDA device function name")
    start.add_argument("--restart", action="store_true", help="replace an existing result file")
    begin = actions.add_parser("begin-pipeline", help="lock the PTXAS/Schedule winner and measure the default Pipeline")
    begin.set_defaults(stage="pipeline")
    begin.add_argument("--reason", required=True, help="why the first-stage search is complete")
    step = actions.add_parser("step", help="propose, validate, measure and profile one candidate")
    step.add_argument("stage", choices=STAGES)
    step.add_argument("--space", type=json.loads, help="JSON dial-to-values map; unlisted dials stay fixed")
    step.add_argument("--focus", action="append", default=[], help="prioritize this editable Pipeline pass (repeatable)")
    step.add_argument("--explore", type=float, default=0.15, help="probability of random exploration")
    step.add_argument("--no-profile", action="store_true")
    step.add_argument("--reason", required=True)
    actions.add_parser("profile", help="profile the current measurement if it passed").add_argument("--kernel")
    actions.add_parser("status", help="show latest measurement and cumulative gains")
    actions.add_parser("finish", help="save the winner after all group minimums are met").add_argument("--reason", required=True)
    return parser.parse_args(argv)


def tune(operator, wrapper, *, root, pipeline_length, buffer_names, argv=None):
    """Return control to the agent after each measurement, including the initial baseline."""
    args = _arguments(argv)
    operator = _operator_name(operator)
    path = root / "examples/autodial/results" / f"{operator}.json"
    if not args.action:
        args = _arguments(["status" if path.exists() else "start"])
    if args.action == "start":
        if path.exists() and not args.restart:
            raise FileExistsError(f"{path} exists; resume with status or explicitly start --restart")
        if args.budget < MIN_BUDGET:
            raise ValueError(f"--budget must be at least {MIN_BUDGET} for the required PTXAS, Schedule and Pipeline rounds")
        if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0 or args.seed < 0:
            raise ValueError("Repeats and timeout must be positive; seed must be nonnegative")
        settings = {key: getattr(args, key) for key in ("budget", "repeats", "timeout", "seed")}
        settings.update(pipeline_length=pipeline_length, buffer_names=list(buffer_names))
        record = {
            "schema_version": 2,
            "operator": operator,
            "hardware": hardware_info(),
            "wrapper": str(wrapper.relative_to(root)),
            "result_path": str(path.relative_to(root)),
            "settings": settings,
            "kernel": args.kernel,
            "status": "active",
            "used": 0,
            "phases": {stage: {"trials": [], "rounds": 0, "failed": 0, "speedup": 1.0, "latency_reduction_pct": 0.0} for stage in STAGES},
        }
        baseline = {"experiment": 0, "stage": "baseline", **_measure(wrapper, root, settings, empty_config())}
        record["baseline"] = baseline
        if baseline["status"] != "ok":
            record["status"] = "baseline_failed"
            _save_record(path, record)
            raise RuntimeError(f"Baseline failed: {baseline['error']}")
        record["best"] = {"config": baseline["config"], "latency_ms": baseline["mean_ms"], "speedup": 1.0, "experiment": 0}
    else:
        record = json.loads(path.read_text())
        if record.get("schema_version") != 2 or record["wrapper"] != str(wrapper.relative_to(root)):
            raise ValueError("Incompatible AutoDial result; back it up before using start --restart")
        _count_attempts(record)
        if args.action == "status":
            _print_summary(record)
            return record
        if set(record["phases"]) != set(STAGES) or record["baseline"]["config"]["schedule"].keys() - set(SCHEDULE_NAMES):
            raise ValueError("AutoDial tuning options changed; back up the result before using start --restart")
        settings = record["settings"]
        if settings["pipeline_length"] != pipeline_length or settings["buffer_names"] != list(buffer_names):
            raise ValueError("Wrapper search dimensions changed; do not mix tuning sessions")
        if record["status"] != "active" and not (args.action == "profile" and record["status"] == "finished"):
            raise ValueError(f"Session is {record['status']}; no further trials allowed")
        pipeline = record["phases"]["pipeline"]
        if pipeline["trials"] and "frozen_best" not in pipeline:
            raise ValueError("Legacy Pipeline history has no frozen first-stage winner; back up the result before using start --restart")
        if record["status"] == "active" and "frozen_best" in pipeline and _pending_rounds(record, DIAL_STAGES):
            raise ValueError("Session locked before both stage 1 minimums were met; back up the result before using start --restart")
        if args.action != "finish" and hardware_info() != record["hardware"]:
            raise ValueError("Hardware or runtime changed; do not combine measurements from different environments")
        if args.action in ("step", "begin-pipeline"):
            _step(record, args, wrapper, root, path)

    if args.action != "finish":
        last = _history(record)[-1]
        if args.action == "profile" and last["status"] != "ok":
            raise ValueError("Cannot profile an unsuccessful trial")
        if last["status"] == "ok" and not getattr(args, "no_profile", False):
            _save_record(path, record)
            kernel = getattr(args, "kernel", None) or record["kernel"]
            try:
                last["ncu"] = profile(wrapper, last, repo_root=root, kernel=kernel, timeout=settings["timeout"])
            except Exception as exc:
                last["ncu"] = {"status": "failed", "error": str(exc)}
            if last["ncu"].get("launch"):
                record["kernel"] = last["ncu"]["launch"]["Kernel Name"]
    if args.action == "finish" or (record["used"] >= settings["budget"] and record["status"] == "active"):
        _require_rounds(record, "finish")
        record["stop_reason"] = args.reason if args.action == "finish" else "Candidate budget reached"
        _write_back_config(wrapper, record["best"]["config"])
        record["status"] = "finished"
    _save_record(path, record)
    _print_summary(record)
    return record


def main(argv: list[str] | None = None) -> None:
    root = repo_root()
    sys.path.insert(0, str(root))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-env", help="check CUDA and the TileLang import")
    create = commands.add_parser("create", help="create an isolated operator wrapper")
    create.add_argument("--operator", required=True)
    create.add_argument("--source")
    create.add_argument("--entrypoint")
    create.add_argument("--pipeline-length", type=int)
    create.add_argument("--buffer-name", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "check-env":
        check_environment()
        return
    operator = _operator_name(args.operator)
    output = create_wrapper(
        operator,
        _find_source(operator, root, args.source),
        root=root,
        entrypoint=args.entrypoint,
        pipeline_length=args.pipeline_length,
        buffer_names=tuple(args.buffer_name),
    )
    print(output.relative_to(root))


if __name__ == "__main__":
    main()
