---
name: autodial-tuning
description: Tune an existing TileLang CUDA operator with four Bayesian phases for PTXAS, TIR, Schedule and compiler Pipeline configuration. Use for autodial-tuning or per-operator experiments with pass order, switches, arguments, insertion, deletion and repetition, including GEMM and FlashAttention.
---

# AutoDial Tuning

Tune compiler parameters and CUDA lowering pipelines for an existing TileLang operator. Do not modify the original operator, TileLang compiler sources, or unrelated examples. The generated `examples/autodial/auto_<operator>.py` is the only tuning entry point.

## Required Workflow

Run every command from the repository root after activating the repository environment:

```bash
source ../.venv/bin/activate
```

1. Do not launch a separate `check-env` or external `tune` command. The generated wrapper performs the environment check as part of its own tuning run and stops before the baseline if CUDA or the repository TileLang import is unavailable.
2. Locate the existing operator example and its benchmark entry point. Prefer an entry point named `run_benchmark(argv=None, *, dials=None)`; otherwise use `main(dials=None)`. The entry point must already create the kernel through TileLang's JIT interface and return the measured kernel latency in milliseconds. Do not rewrite the operator logic in the wrapper.
3. Generate `examples/autodial/auto_<operator>.py` with `scripts/autodial.py create`. The generated file must import the original operator by path, pass a `config` through its existing `dials`/JIT path, preserve the original input sizes and timing method, explicitly contain all 27 dials below initialized to `None`, and contain the complete tuning loop so it can be run directly:
   - PTXAS: `register-usage-level`, `force-load-cache`, `force-store-cache`, `opt-level`, `maxrregcount`.
   - TIR: `auto_max_step`, `auto_max_extent`, `unroll_local_access`, `layout_cost_model`, `enable_async_copy`.
   - Schedule: `num_stages`, `coalesced_width`, `prefer_instruction`, `gemm_warp_policy`, `pipeline_stage`, `pipeline_order`, `tile_grouping`, `synchronization`, `buffer_reuse`, `loop_interchange`, `hoist_invariant_load`, `reuse_predicate`, `epilogue_fusion`, `loop_fusion`, `reduction_fusion`, `buffer_versions`, `per_buffer_cache_policy`.
4. The generated wrapper must put the repository root at the front of `sys.path` and `PYTHONPATH` before importing `tilelang` or the source operator. Always use the current repository source, never an already-installed TileLang package from the virtual environment.
5. Keep the generated four-phase budget unless the user requests a different scope. No hand-written list of pipelines is needed. Execute only the generated wrapper to start tuning:

   ```bash
   python examples/autodial/auto_<operator>.py
   ```

   Do not invoke `python .agents/skills/autodial-tuning/scripts/autodial.py tune ...` as the tuning command. The wrapper may import shared helper code internally, but it owns the experiment lifecycle.
6. The wrapper must first run the baseline three times with the all-`None` configuration. Extract the latency marker from each run, average the three values, and store it as the Baseline before proposing any candidate.
7. Use the default sequential phases (140 Bayesian trials total, excluding baseline measurements):
   - PTXAS: 20 Bayesian-optimization rounds; TIR and Schedule remain `None`.
   - TIR: 40 rounds; the best PTXAS values found so far are fixed and Schedule remains `None`.
   - Schedule: 60 rounds; the best PTXAS and TIR values found so far are fixed.
   - Pipeline: freeze the best cumulative dials from the preceding phases. Measure the default compiler pipeline separately, then run **20 Bayesian trials jointly tuning pass configuration**. The baseline does not consume a trial.
8. Each proposed active-stage dial must have a concrete value. Validate static constraints from `tilelang/cuda/compile_options/ptxas.py`, `tir.py`, and `schedule.py` before launching the benchmark. Keep `pipeline_stage` and `pipeline_order` the same length, make `pipeline_order` a zero-based permutation, and use the operator's actual pipeline statement count. Keep `per_buffer_cache_policy` a concrete mapping; include known buffer names when they can be identified from the operator.
9. Evaluate configurations serially. Each configuration is run three times and averaged. Skip duplicate configurations. A compile error, runtime error, missing latency marker, or timeout is recorded with its reason and does not stop later rounds. Do not add alternate shapes, a second benchmark, a separate profiling pass, or unrelated correctness/performance experiments; preserve the source operator's existing benchmark behavior.
10. Save a JSON record under `examples/autodial/results/<operator>.json` after the Baseline and after every tuning round. Include hardware information, each configuration, the three individual times, mean time, historical best time, speedup, status, and failure details when applicable.
11. After all phases, write the historical fastest cumulative configuration back into the generated wrapper's `saved_config()`. If no candidate beats the baseline, keep the baseline configuration. Report latency and speedup for the baseline and each active phase, followed by the final configuration and result path.

## Pipeline: Bayesian Configuration Search

Inspect the compiler's current strings before editing. These commands do not benchmark anything:

```bash
python .agents/skills/autodial-tuning/scripts/pipeline.py
python .agents/skills/autodial-tuning/scripts/pipeline.py --stage optimization --check TirSimplify --expected 2
```

`prologue` binds the target and checks frontend IR; `tile_lowering` handles warp specialization, software pipelining, layout and tile ops; `optimization` lowers buffers and loops through the host/device split; `epilogue` handles synchronization and launch lowering. This is independent of the loop annotations `schedule.pipeline_stage` and `schedule.pipeline_order`.

Choose a search focus from the operator's actual loops and memory operations. In the generated wrapper's `tune(...)` call, leave `pipeline_focus=()` for broad exploration or prioritize pass names, e.g. `pipeline_focus=("VectorizeLoop", "UnrollLoop")` for a tiled GEMM with vectorized copies, or `pipeline_focus=("HoistIfThenElse", "MergeIfStmt")` for masked branches. This is a preference during exploration, not a fixed list of candidates or a restriction on later combinations.

Use [PipelineOptimizer](scripts/pipeline.py) to combine any of these edits within one trial, including across stages:

| Edit | Example or boundary |
|---|---|
| Reorder | Swap adjacent movable calls within a stage; accumulate swaps across trials. |
| Toggle a feature | `VectorizeLoop(enable_vectorize=False)` converts vectorized loops to serial loops. It is **not** deletion. `Simplify(simplify_arguments=True)` enables argument simplification. |
| Change arguments | Try `HoistIfThenElse(variant="basic")` or adjust shared-memory `align_bytes` while preserving dynamic reuse flags. |
| Insert | Add `Simplify` before `VectorizeLoop` or `TirSimplify` before `StorageRewrite`. |
| Delete | Set copies to zero for optional optimizations such as `LoopUnswitching` or `MergeIfStmt`. |
| Repeat | Set copies to two for a specific occurrence of a repeatable pass such as `Simplify` or `RemoveNoOp`. |

1. Measure the frozen configuration **without** `dials.pipeline` three times. Record `get_default_pipeline()` and the mean in `phases.pipeline.baseline`. If this fails, stop the phase and retain the earlier winner.
2. Seed the Gaussian process with that baseline. Explore untried edit types, then refine promising measured combinations. Each round ranks unseen configurations by predicted latency, evaluates one and feeds back its result. Deduplicate by rendered strings; never precompute a fixed list of complete pipelines.
3. Keep the compiler's validation, layout, required lowering, host/device split and synchronization boundaries intact. Use only the searcher's permitted edits and preserve all other calls, arguments and conditions. The allowlist does not prove correctness: retain the original checks, penalize failures and continue.
4. Render each candidate afresh from the default calls and selected edits. Pass only changed stages as complete strings in `dials["pipeline"]` directly through the original benchmark and JIT. Never use globals, environment variables or leftover trial overrides. For example, `TirSimplify,VectorizeLoop,StorageRewrite` can become `TirSimplify,Simplify,VectorizeLoop(enable_vectorize=False),StorageRewrite` in one trial. Do not assume this is faster or attribute a joint gain to either edit alone.
5. Inspect `phases.pipeline.trials[].edits` (zero-based original stage slots, before insertion/deletion), full overrides and `speedup_vs_default`. Report `phases.pipeline.best_vs_default` separately from overall speedup against the all-`None` baseline. Keep the default if no candidate beats it; write back a custom pipeline only if it also beats the historical best.

For an explicitly requested Pipeline-only experiment, set `ROUNDS = {"ptxas": 0, "tir": 0, "schedule": 0, "pipeline": 20}`. Set `"pipeline": 0` to skip Pipeline search for a parameter-only run. `--pipeline-length` describes loop statements, not the number of Bayesian trials.

## Configuration and Safety Rules

- Keep all experiments on the current GPU and run configurations serially.
- The generated wrapper must use the repository checkout as the authoritative TileLang import source.
- The generated wrapper must be executable on its own; do not require a second `tune` command.
- Treat the original operator's arguments, shapes, correctness checks, and benchmark backend as authoritative.
- Do not add a second benchmark or a separate performance-analysis pass.
- If a phase does not beat the current historical best, retain the previous best configuration and record that no improvement occurred.
- Do not start a tuning experiment while implementing or validating this Skill unless the user explicitly asks for an experiment.

## Commands

From the repository root, generate the wrapper and then execute that wrapper directly:

```bash
source ../.venv/bin/activate
python .agents/skills/autodial-tuning/scripts/autodial.py create --operator flash_attention --source examples/flash_attention/example_gqa_bwd.py
python examples/autodial/auto_flash_attention.py
```

Use `--pipeline-length` when the operator's pipeline statement count cannot be inferred safely. Use `--buffer-name` repeatedly when the operator has per-buffer cache-policy names that are not obvious from its source.
