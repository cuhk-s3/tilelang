"""Inspect and edit CUDA pass sequences without changing the source operator.

From a generated wrapper (the scripts directory is on sys.path)::

    from pipeline import check_pass, get_default_pipeline, jit_with_pipeline, replace_pass

    stage = get_default_pipeline()["optimization"]
    check_pass(stage, "TirSimplify", expected=2)
    edited = replace_pass(stage, "VectorizeLoop", "Simplify,VectorizeLoop(enable_vectorize=False)")
    edited += ",RemoveNoOp"
    check_pass(edited, "RemoveNoOp", expected=2)
    gemm = jit_with_pipeline(_load_source().matmul, {"optimization": edited}, dials=saved_config())
    kernel = gemm.compile(M=256, N=256, K=256, block_M=128, block_N=128, block_K=32)

PipelineOptimizer combines these kinds of edits in agent-directed trials.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import tilelang
from bayes import BayesianOptimizer, Dimension
from tilelang.cuda.compile_options.schedule import LOOP_REWRITE_OPTIONS
from tilelang.cuda.pipeline import get_default_pipeline, parse_pipeline_stage
from tilelang.jit import JITImpl


def count_pass(sequence: str, name: str) -> int:
    """Count complete pass names, not substrings, argument values or runtime invocations."""
    return sum(call.name == name for call in parse_pipeline_stage(sequence))


def check_pass(sequence: str, name: str, expected: int = 1) -> None:
    """Reject a missing or ambiguous edit anchor; use expected=0 to check deletion."""
    actual = count_pass(sequence, name)
    if actual != expected:
        raise ValueError(f"Expected {expected} occurrence(s) of {name}, found {actual}")


def replace_pass(sequence: str, name: str, replacement: str, *, expected: int = 1) -> str:
    """Replace complete calls (including arguments); an empty replacement deletes them."""
    check_pass(sequence, name, expected)
    parse_pipeline_stage(replacement)
    source = f"[{sequence}]"
    parts = []
    for node in ast.parse(source, mode="eval").body.elts:
        func = node.func if isinstance(node, ast.Call) else node
        if func.id != name:
            parts.append(ast.get_source_segment(source, node))
        elif replacement.strip():
            parts.append(replacement)
    return ",".join(parts)


class PipelineOptimizer(BayesianOptimizer):
    """Search permutations and independent edits anchored to original pass occurrences."""

    def __init__(self, *, seed: int, schedule: dict, focus: tuple[str, ...] = ()):
        super().__init__([], seed=seed, length_scale=1.5)
        self.focus_slots = set()
        movable = {
            "InjectAssumes",
            "Simplify",
            "IfStmtBinding",
            "UnrollLoop",
            "TirSimplify",
            "VectorizeLoop",
            "LoopUnswitching",
            "RenormalizeSplitPattern",
            "RemoveNoOp",
            "HoistIfThenElse",
            "MergeIfStmt",
        }
        if any(schedule.get(key.removeprefix("tl.")) for key in LOOP_REWRITE_OPTIONS):
            movable.add("OptimizeScheduleLoops")
        if schedule.get("reuse_predicate"):
            movable.add("CommonSubexprElim")

        optional = {"LoopUnswitching", "HoistIfThenElse", "MergeIfStmt", "RemoveNoOp"}
        repeatable = {"Simplify", "TirSimplify", "RemoveNoOp", "MergeIfStmt"}
        insert_before = {
            "VectorizeLoop": ("Simplify", "RemoveNoOp"),
            "UnrollLoop": ("Simplify", "TirSimplify"),
            "LoopUnswitching": ("Simplify",),
            "StorageRewrite": ("TirSimplify", "RemoveNoOp"),
            "HoistIfThenElse": ("Simplify",),
        }
        toggles = {"VectorizeLoop": "VectorizeLoop(enable_vectorize=False)", "Simplify": "Simplify(simplify_arguments=True)"}
        parameters = {
            "HoistIfThenElse": 'HoistIfThenElse(variant="basic")',
            "MergeSharedMemoryAllocations": (
                "MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,align_bytes=32,disable_reuse=disable_reuse)"
            ),
        }
        self.defaults = get_default_pipeline()
        self.tokens = {}
        self.default_point = {}
        self.groups = {}
        self.swaps = []
        editable = set()
        for stage, sequence in self.defaults.items():
            source = f"[{sequence}]"
            nodes = ast.parse(source, mode="eval").body.elts
            self.tokens[stage] = []
            self.default_point[stage] = list(range(len(nodes)))
            names = [call.name for call in parse_pipeline_stage(sequence)]
            for index, (node, name) in enumerate(zip(nodes, names, strict=True)):
                token = ast.get_source_segment(source, node)
                slot = f"{stage}.{name}[{index}]"
                self.tokens[stage].append((slot, token))
                if name in focus:
                    self.focus_slots.add(slot)
                choices = {}
                if name in insert_before:
                    choices["insert"] = ("", *insert_before[name])
                if name in toggles:
                    choices["toggle"] = (token, toggles[name])
                if name in parameters:
                    choices["parameter"] = (token, parameters[name])
                if name in optional or name in repeatable:
                    copies = (0, 1) if name in optional else (1,)
                    choices["copies"] = copies + (2,) if name in repeatable else copies
                if choices:
                    editable.add(name)
                    group = [Dimension(f"{slot}.{kind}", values) for kind, values in choices.items()]
                    self.groups[slot] = group
                    self.dimensions.extend(group)
                    for dial in group:
                        self.default_point[dial.name] = 1 if dial.name.endswith(".copies") else dial.values[0]
            for index, (left, right) in enumerate(zip(names, names[1:])):
                if left in movable and right in movable:
                    self.swaps.append((stage, index))
                    editable.update((left, right))
        if unknown := set(focus) - editable:
            raise ValueError(f"Unavailable Pipeline focus {sorted(unknown)}; editable passes: {sorted(editable)}")

    def overrides(self, point):
        """Expand each slot after permutation, keeping inserts attached to their target."""
        result = {}
        for stage, tokens in self.tokens.items():
            calls = []
            for index in point[stage]:
                slot, token = tokens[index]
                if before := point.get(f"{slot}.insert"):
                    calls.append(before)
                call = point.get(f"{slot}.toggle", point.get(f"{slot}.parameter", token))
                calls.extend([call] * point.get(f"{slot}.copies", 1))
            sequence = ",".join(calls)
            if sequence != self.defaults[stage]:
                result[stage] = sequence
        return result

    def changes(self, point):
        """Describe edits relative to the compiler defaults, not the previous trial."""
        edits = {}
        for key, value in point.items():
            if value == self.default_point[key]:
                continue
            if key in self.defaults:
                for position, original in enumerate(value):
                    if original != position:
                        slot, _ = self.tokens[key][original]
                        edits[f"{slot}.position"] = position
            else:
                edits[key] = value
        return edits

    def observe(self, point, objective):
        """Use default latency as the GP prior and cap penalties for failed trials."""
        if not self.observations:
            self.baseline_ms = objective
        super().observe(point, min(objective - self.baseline_ms, self.baseline_ms))

    def _point_key(self, point):
        return super()._point_key(self.overrides(point))

    def _encode(self, point):
        positions = [self.np.argsort(point[stage]) for stage in self.defaults]
        return self.np.concatenate([*positions, super()._encode(point)])

    def _neighbors(self, point):
        for stage, index in self.swaps:
            order = list(point[stage])
            order[index], order[index + 1] = order[index + 1], order[index]
            yield {**point, stage: order}
        for slot, group in self.groups.items():
            for values in product(*(dial.values for dial in group)):
                patch = {dial.name: value for dial, value in zip(group, values, strict=True)}
                if patch.get(f"{slot}.copies") == 0:
                    patch = {key: self.default_point[key] for key in patch}
                    patch[f"{slot}.copies"] = 0
                if any(point[key] != value for key, value in patch.items()):
                    yield {**point, **patch}

    def _candidate_points(self):
        """Explore edit families, then refine the best measurements across slots and stages."""
        seen = set(self._seen)
        candidates = []
        ranked = sorted(self.observations, key=lambda item: item[1])
        parents = [point for point, cost in ranked if cost < self.baseline_ms and point != self.default_point]
        for point in [self.default_point, *parents[:5]]:
            for neighbor in self._neighbors(point):
                key = self._point_key(neighbor)
                if key not in seen:
                    seen.add(key)
                    candidates.append(neighbor)
        self.rng.shuffle(candidates)
        return candidates

    def _preferred_points(self, candidates):
        if self.focus_slots:
            focused = [point for point in candidates if any(key.rsplit(".", 1)[0] in self.focus_slots for key in self.changes(point))]
            candidates = focused or candidates
        tried = {kind for point, _ in self.observations for kind in self._kinds(point)}
        exploring = [point for point in candidates if self._kinds(point) - tried]
        return exploring or candidates

    def _kinds(self, point):
        kinds = set()
        for key, value in self.changes(point).items():
            if key.endswith(".copies"):
                kinds.add("delete" if value == 0 else "repeat")
            else:
                kinds.add(key.rsplit(".", 1)[1])
        return kinds


def jit_with_pipeline(operator, pipeline: dict[str, str], *, dials=None, **jit_options):
    """Rewrap a JIT operator or plain factory with an isolated pipeline and optional parameter dials."""
    if isinstance(operator, JITImpl):
        for key in ("out_idx", "target", "target_host", "execution_backend", "verbose", "debug_root_path", "compile_flags"):
            jit_options.setdefault(key, getattr(operator, key))
        configs = dict(operator.pass_configs or {})
        configs.pop(tilelang.PassConfigKey.TL_PIPELINE, None)
        configs.update(jit_options.get("pass_configs") or {})
        jit_options["pass_configs"] = configs
        operator = operator.func.orig_func
    return tilelang.jit(dials={**(dials or {}), "pipeline": pipeline}, **jit_options)(operator)


def main():
    stages = get_default_pipeline()
    parser = argparse.ArgumentParser(description="Print the default CUDA pass sequences or check an edit anchor.")
    parser.add_argument("--stage", choices=stages)
    parser.add_argument("--check", metavar="PASS")
    parser.add_argument("--expected", type=int, default=1)
    args = parser.parse_args()
    if args.check:
        if not args.stage:
            parser.error("--check requires --stage")
        check_pass(stages[args.stage], args.check, args.expected)
    print(stages[args.stage] if args.stage else json.dumps(stages, indent=2))


if __name__ == "__main__":
    main()
