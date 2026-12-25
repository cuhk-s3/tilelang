---
name: autodial-tuning
description: Automatically tune TileLang compiler dials for an existing CUDA operator by generating an isolated wrapper, benchmarking configurations, and saving the best result. Use when the user explicitly asks to use autodial-tuning for an operator such as FlashAttention or GEMM.
---

# AutoDial Tuning

Use this skill only for compiler-parameter tuning of an existing TileLang CUDA operator. Do not modify the original operator, TileLang compiler sources, or unrelated examples. The generated `examples/autodial/auto_<operator>.py` is the only tuning entry point.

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
5. Execute only the generated wrapper to start tuning:

   ```bash
   python examples/autodial/auto_<operator>.py
   ```

   Do not invoke `python .agents/skills/autodial-tuning/scripts/autodial.py tune ...` as the tuning command. The wrapper may import shared helper code internally, but it owns the experiment lifecycle.
6. The wrapper must first run the baseline three times with the all-`None` configuration. Extract the latency marker from each run, average the three values, and store it as the Baseline before proposing any candidate.
7. Use the default sequential phases:
   - PTXAS: 20 Bayesian-optimization rounds; TIR and Schedule remain `None`.
   - TIR: 40 rounds; the best PTXAS values found so far are fixed and Schedule remains `None`.
   - Schedule: 60 rounds; the best PTXAS and TIR values found so far are fixed.
8. Each proposed active-stage dial must have a concrete value. Validate static constraints from `tilelang/cuda/compile_options/ptxas.py`, `tir.py`, and `schedule.py` before launching the benchmark. Keep `pipeline_stage` and `pipeline_order` the same length, make `pipeline_order` a zero-based permutation, and use the operator's actual pipeline statement count. Keep `per_buffer_cache_policy` a concrete mapping; include known buffer names when they can be identified from the operator.
9. Evaluate configurations serially. Each configuration is run three times and averaged. Skip duplicate configurations. A compile error, runtime error, missing latency marker, or timeout is recorded with its reason and does not stop later rounds. Do not add alternate shapes, a second benchmark, a separate profiling pass, or unrelated correctness/performance experiments; preserve the source operator's existing benchmark behavior.
10. Save a JSON record under `examples/autodial/results/<operator>.json` after the Baseline and after every tuning round. Include hardware information, each configuration, the three individual times, mean time, historical best time, speedup, status, and failure details when applicable.
11. After all phases, write the historical fastest cumulative configuration back into the generated wrapper's `config`. If no candidate beats the baseline, keep the baseline configuration. Print a table for Baseline, PTXAS, TIR, and Schedule with latency and speedup, followed by the final configuration and result path.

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
