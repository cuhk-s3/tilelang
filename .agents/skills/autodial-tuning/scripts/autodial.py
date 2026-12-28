"""Generate standalone staged Bayesian tuning wrappers for TileLang CUDA examples."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import pprint
import random
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

from bayes import BayesianOptimizer, Dimension
from runner import Evaluation, check_environment, evaluate, hardware_info


PTXAS_NAMES = (
    "register-usage-level",
    "force-load-cache",
    "force-store-cache",
    "opt-level",
    "maxrregcount",
)
TIR_NAMES = (
    "auto_max_step",
    "auto_max_extent",
    "unroll_local_access",
    "layout_cost_model",
    "enable_async_copy",
)
SCHEDULE_NAMES = (
    "num_stages",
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
)
DEFAULT_ROUNDS = {"ptxas": 20, "tir": 40, "schedule": 60, "pipeline": 20}
STAGES = tuple(DEFAULT_ROUNDS)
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
        "tir": dict.fromkeys(TIR_NAMES),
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
    selected_pipeline_length = pipeline_length or _infer_pipeline_length(operator, source)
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
ROUNDS = {DEFAULT_ROUNDS!r}
REPEATS = 3
TIMEOUT_SECONDS = 300.0
SEED = 0


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))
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
    sys.path.insert(0, str(SOURCE_FILE.parent))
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
        rounds=ROUNDS,
        repeats=REPEATS,
        timeout=TIMEOUT_SECONDS,
        seed=SEED,
        pipeline_focus=(),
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
    if stage == "tir":
        return [
            Dimension("auto_max_step", (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)),
            Dimension("auto_max_extent", (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)),
            Dimension("unroll_local_access", (False, True)),
            Dimension("layout_cost_model", ("register-count", "io-aware")),
            Dimension("enable_async_copy", (False, True)),
        ]
    if stage != "schedule":
        raise ValueError(f"Unknown tuning stage: {stage}")
    return [
        Dimension("num_stages", (1, 2, 3, 4, 5, 6)),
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
    ]


def _compose_config(fixed: dict[str, dict[str, Any]], stage: str, point: dict[str, Any]) -> dict[str, dict[str, Any]]:
    config = copy.deepcopy(fixed)
    for name, value in point.items():
        config[stage][name] = copy.deepcopy(value)
    return config


def _validate_config(config: dict[str, dict[str, Any]]) -> None:
    from tilelang.cuda.compile_options import merge_dials, ptxas, schedule, tir

    compiler_ptxas_names = tuple(ptxas.PTXAS_OPTIONS.values())
    compiler_tir_names = tuple(name for names in tir.TIR_OPTIONS.values() for name in (names if isinstance(names, tuple) else (names,)))
    compiler_schedule_names = tuple(schedule.SCHEDULE_OPTIONS.values())
    schemas_match = (
        set(compiler_ptxas_names) == set(PTXAS_NAMES)
        and set(compiler_tir_names) == set(TIR_NAMES)
        and set(compiler_schedule_names) == set(SCHEDULE_NAMES)
    )
    if not schemas_match:
        raise RuntimeError("TileLang compile-option schemas no longer match the AutoDial 27-dial schema")
    merged = merge_dials(config)
    schedule.get_schedule_options(merged)
    tir.get_tir_options(merged)
    ptxas.get_ptxas_options(merged)


def _save_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def _speedup(baseline_ms: float | None, latency_ms: float | None) -> float | None:
    if baseline_ms is None or latency_ms is None or latency_ms <= 0:
        return None
    return baseline_ms / latency_ms


def _print_summary(record: dict[str, Any]) -> None:
    baseline_ms = record["baseline"].get("mean_ms")
    print("\n| Stage | Time (ms) | Speedup |")
    print("|---|---:|---:|")
    print(f"| Baseline | {baseline_ms:.6f} | 1.0000x |")
    for stage in record["phases"]:
        summary = record["phases"][stage]["best_after_phase"]
        latency = summary.get("latency_ms")
        speedup = summary.get("speedup")
        latency_text = "n/a" if latency is None else f"{latency:.6f}"
        speedup_text = "n/a" if speedup is None else f"{speedup:.4f}x"
        print(f"| {stage.upper()} | {latency_text} | {speedup_text} |")
    pipeline = record["phases"]["pipeline"]
    if "best_vs_default" in pipeline:
        best = pipeline["best_vs_default"]
        print(f"\nPipeline default: {pipeline['baseline']['mean_ms']:.6f} ms; best: {best['latency_ms']:.6f} ms ({best['speedup']:.4f}x)")
    elif "baseline" in pipeline:
        print(f"\nPipeline skipped: {pipeline['baseline']['error']}")
    print("\nFinal configuration:")
    print(json.dumps(record["best"]["config"], indent=2, sort_keys=True))
    print(f"\nExperiment record: {record['result_path']}")


def tune(
    operator: str,
    wrapper: Path,
    *,
    root: Path,
    pipeline_length: int,
    buffer_names: tuple[str, ...],
    rounds: dict[str, int],
    repeats: int,
    timeout: float,
    seed: int,
    pipeline_focus: tuple[str, ...] = (),
) -> dict[str, Any]:
    operator = _operator_name(operator)
    phases = {stage: {"rounds": rounds.get(stage, DEFAULT_ROUNDS[stage]), "trials": []} for stage in STAGES}
    result_path = root / "examples/autodial/results" / f"{operator}.json"
    record: dict[str, Any] = {
        "schema_version": 1,
        "operator": operator,
        "wrapper": str(wrapper.relative_to(root)),
        "hardware": hardware_info(),
        "baseline": {},
        "phases": phases,
        "best": {},
        "result_path": str(result_path.relative_to(root)),
    }

    baseline_config = empty_config()
    baseline = evaluate(wrapper, baseline_config, repo_root=root, repeats=repeats, timeout=timeout)
    record["baseline"] = {"config": baseline_config, **baseline.as_dict(), "speedup": 1.0 if baseline.mean_ms else None}
    if baseline.status != "ok" or baseline.mean_ms is None:
        _save_record(result_path, record)
        raise RuntimeError(f"Baseline failed: {baseline.error}")

    best_config = baseline_config
    best_latency = baseline.mean_ms
    record["best"] = {"config": copy.deepcopy(best_config), "latency_ms": best_latency, "speedup": 1.0}
    _save_record(result_path, record)

    for stage_index, (stage, phase) in enumerate(phases.items()):
        stage_seed = seed + stage_index * 1009
        phase_start = best_latency
        fixed = copy.deepcopy(best_config)
        num_rounds = phase["rounds"]
        if stage == "pipeline" and num_rounds:
            from pipeline import PipelineOptimizer

            optimizer = PipelineOptimizer(seed=stage_seed, schedule=fixed["schedule"], focus=pipeline_focus)
            phase["focus"] = list(pipeline_focus)
            default = evaluate(wrapper, fixed, repo_root=root, repeats=repeats, timeout=timeout)
            phase["baseline"] = {"config": fixed, "pipeline": optimizer.defaults, **default.as_dict()}
            if default.status == "ok" and default.mean_ms is not None:
                optimizer.observe(optimizer.default_point, default.mean_ms)
                phase["best_vs_default"] = {"config": fixed, "latency_ms": default.mean_ms, "speedup": 1.0}
                best_latency = min(best_latency, default.mean_ms)
                phase_start = best_latency
                record["best"] = {"config": fixed, "latency_ms": best_latency, "speedup": _speedup(baseline.mean_ms, best_latency)}
            else:
                phase["status"] = "baseline_failed"
                num_rounds = 0
            _save_record(result_path, record)
        elif num_rounds:
            dimensions = _dimensions(stage, pipeline_length, buffer_names, stage_seed)
            optimizer = BayesianOptimizer(dimensions, seed=stage_seed)
        for round_index in range(1, num_rounds + 1):
            point = optimizer.suggest()
            if stage == "pipeline":
                candidate = {**fixed, "pipeline": optimizer.overrides(point)}
            else:
                candidate = _compose_config(fixed, stage, point)
            try:
                _validate_config(candidate)
                evaluation = evaluate(wrapper, candidate, repo_root=root, repeats=repeats, timeout=timeout)
            except Exception as exc:
                evaluation = Evaluation("failed", [], None, f"configuration validation failed: {exc}")
            valid = evaluation.status == "ok" and evaluation.mean_ms is not None
            optimizer.observe(point, evaluation.mean_ms if valid else best_latency * 1000.0 + 1.0)

            improved = valid and evaluation.mean_ms < best_latency
            if improved:
                best_latency = evaluation.mean_ms
                best_config = copy.deepcopy(candidate)
            trial = {
                "round": round_index,
                "config": candidate,
                **evaluation.as_dict(),
                "improved": improved,
                "historical_best_ms": best_latency,
                "speedup": _speedup(baseline.mean_ms, best_latency),
            }
            if stage == "pipeline":
                trial["edits"] = optimizer.changes(point)
                trial["speedup_vs_default"] = _speedup(phase["baseline"]["mean_ms"], evaluation.mean_ms) if valid else None
                if valid and evaluation.mean_ms < phase["best_vs_default"]["latency_ms"]:
                    phase["best_vs_default"] = {
                        "config": candidate,
                        "latency_ms": evaluation.mean_ms,
                        "speedup": trial["speedup_vs_default"],
                    }
            phase["trials"].append(trial)
            record["best"] = {
                "config": copy.deepcopy(best_config),
                "latency_ms": best_latency,
                "speedup": _speedup(baseline.mean_ms, best_latency),
            }
            _save_record(result_path, record)

        phase["improved"] = best_latency < phase_start
        phase["best_after_phase"] = {
            "config": copy.deepcopy(best_config),
            "latency_ms": best_latency,
            "speedup": _speedup(baseline.mean_ms, best_latency),
        }
        _save_record(result_path, record)

    _write_back_config(wrapper, best_config)
    _save_record(result_path, record)
    _print_summary(record)
    return record


def _write_back_config(wrapper: Path, config: dict[str, dict[str, Any]]) -> None:
    content = wrapper.read_text()
    pattern = re.compile(r"(?ms)^([ ]*)# AUTODIAL_CONFIG_START\n.*?^\1# AUTODIAL_CONFIG_END")
    replacement = "# AUTODIAL_CONFIG_START\nconfig = " + _literal_config(config) + "\n# AUTODIAL_CONFIG_END"
    updated, count = pattern.subn(lambda match: textwrap.indent(replacement, match[1]), content, count=1)
    if count != 1:
        raise ValueError(f"Could not find the generated config block in {wrapper}")
    wrapper.write_text(updated)


def _add_common_tuning_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pipeline-length", type=int)
    parser.add_argument("--buffer-name", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)


def main(argv: list[str] | None = None) -> None:
    root = repo_root()
    sys.path.insert(0, str(root))
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check-env", help="check CUDA, GPU, Compute Capability, and TileLang import")

    create_parser = subparsers.add_parser("create", help="create an isolated operator wrapper")
    create_parser.add_argument("--operator", required=True)
    create_parser.add_argument("--source")
    create_parser.add_argument("--entrypoint")
    _add_common_tuning_arguments(create_parser)

    tune_parser = subparsers.add_parser("tune", help="run baseline and staged Bayesian tuning")
    tune_parser.add_argument("--operator", required=True)
    tune_parser.add_argument("--wrapper")
    tune_parser.add_argument("--source")
    _add_common_tuning_arguments(tune_parser)
    tune_parser.add_argument("--repeats", type=int, default=3)
    tune_parser.add_argument("--timeout", type=float, default=300.0)
    for stage, count in DEFAULT_ROUNDS.items():
        tune_parser.add_argument(f"--{stage}-rounds", type=int, default=count)

    args = parser.parse_args(argv)
    if args.command == "check-env":
        check_environment()
        return

    operator = _operator_name(args.operator)
    source = _find_source(operator, root, args.source)
    pipeline_length = args.pipeline_length or _infer_pipeline_length(operator, source)
    buffer_names = tuple(args.buffer_name) or KNOWN_BUFFER_NAMES.get(operator, ())

    if args.command == "create":
        output = create_wrapper(
            operator,
            source,
            root=root,
            entrypoint=args.entrypoint,
            pipeline_length=pipeline_length,
            buffer_names=buffer_names,
        )
        print(output.relative_to(root))
        return

    wrapper = (root / args.wrapper).resolve() if args.wrapper else root / "examples/autodial" / f"auto_{operator}.py"
    if not wrapper.is_file():
        create_wrapper(operator, source, root=root, pipeline_length=pipeline_length, buffer_names=buffer_names)
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    rounds = {stage: getattr(args, f"{stage}_rounds") for stage in STAGES}
    if any(value < 0 for value in rounds.values()):
        raise ValueError("round counts must be nonnegative")
    tune(
        operator,
        wrapper,
        root=root,
        pipeline_length=pipeline_length,
        buffer_names=buffer_names,
        rounds=rounds,
        repeats=args.repeats,
        timeout=args.timeout,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
