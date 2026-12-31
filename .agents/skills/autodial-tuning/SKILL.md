---
name: autodial-tuning
description: Tune an existing TileLang CUDA operator using NVIDIA Nsight Compute (NCU) and agent-guided Bayesian search over PTXAS, Schedule and compiler Pipeline passes. Use for AutoDial, per-operator GPU bottleneck analysis during tuning, or experiments with pass order, switches, arguments, insertion, deletion and repetition.
---

# AutoDial tuning

**Use two stages, in order. Each group requires at least 10 Bayesian search rounds.** First tune PTXAS and Schedule against the default compiler Pipeline. Save and lock their joint winner with `begin-pipeline`, then tune only Pipeline. Inspect NCU and timings after each measurement to decide the next action, including whether to continue beyond each minimum. Do not script a batch of `step` commands or ask the user to choose each trial. Only run a tuning experiment when requested, not when developing this Skill.

## Start from the original benchmark

1. Work from the repository root with `source ../.venv/bin/activate`. Inspect the operator and its JIT path. Prefer `run_benchmark(argv=None, *, dials=None)` or `main(dials=None)`. Require the entry to pass dials to the target JIT, validate outputs against the original reference (raising on failure), and return the target benchmark latency in milliseconds. Do not equate a successful process with correctness if the entry lacks a check. If there is no suitable entry or existing wrapper, resolve that prerequisite before tuning. Never edit the operator or compiler to run an experiment.
2. Keep shapes, inputs, checks, benchmark backend and GPU unchanged. Check the number of statements inside `T.Pipelined` and any buffer names. Reuse a compatible `examples/autodial/auto_<operator>.py` or generate a **new** wrapper with [autodial.py](scripts/autodial.py). `create` overwrites the named wrapper; do not overwrite a saved winner. Use `--pipeline-length` for the actual statement count and repeat `--buffer-name` for cache policies if inference is insufficient.
3. Run the wrapper serially, one action at a time. For example, with a fresh experiment name:

```bash
source ../.venv/bin/activate
python .agents/skills/autodial-tuning/scripts/autodial.py create --operator gemm_ncu --source examples/gemm/example_gemm.py --pipeline-length 3 --buffer-name A --buffer-name B --buffer-name C
wrapper=examples/autodial/auto_gemm_ncu.py
python "$wrapper" start --budget 80
```

`start` checks the environment, benchmarks all 21 Schedule and 5 PTXAS dials at `None` with the default compiler pipeline, then profiles the successful baseline. It does **not** propose a candidate. The default is three independent runs averaged, a 300-second timeout per run or NCU invocation, and a safety ceiling of 100 candidate attempts across **all** groups. Configure with `--repeats`, `--timeout`, `--budget`, `--seed`. A failed baseline stops the session. `status` reads the existing record without measuring. Do not use `start --restart` unless replacing that record is intended. Never mix results across changed sources, shapes, hardware or builds.

`--budget` must be at least **30**. If the user's ceiling is smaller, explain the conflict instead of increasing it. The script reserves each group's outstanding minimum. Budget 80 leaves 50 extra rounds to share across all three groups. Leave more than 10 for Pipeline if the evidence suggests promising pass edits. Failed candidate attempts count; the initial baseline, default Pipeline control and NCU replays consume neither budget nor search rounds.

## Identify the kernel and read the evidence

[runner.py](scripts/runner.py) uses the checkout and passes each configuration directly to `main(dials=...)` in isolated processes. [ncu.py](scripts/ncu.py) discovers CUDA device symbols from the JIT output, including cache hits. A separate process runs the same configuration and inputs, replacing TileLang `do_bench` timing with a single NVTX-scoped callback. This keeps CUPTI timing, setup and reference checks out of the profile. NCU filters by exact device function name and captures one matching launch. Only unprofiled benchmark means rank candidates; NCU duration is diagnostic.

- Inspect the printed `kernels`. A single emitted symbol is selected automatically. For multiple symbols, identify the actual timed bottleneck from the source, not the first launch or the Python name. Use `start --kernel SYMBOL` if known, or `python "$wrapper" profile --kernel SYMBOL` after discovery. The selection persists. For FlashAttention distinguish the main backward kernel from forward, preprocessing and postprocessing. Report that a single launch does not represent all work in a composite benchmark.
- Read `examples/autodial/results/<operator>.json`. `baseline.ncu` and successful `phases.<group>.trials[].ncu` include `launch`, `sections`, `rules`, `missing` or an error. Metrics preserve `name`, `unit`, `value` and optional `body`; inspect body rows for warp stalls and compute pipes, not just the console headers. Compare the same kernel and units against the baseline and best experiment. Never interpret missing counters as zero.
- If results are missing, check `ncu --version`, `ncu --list-sections`, counter access, target selection and whether the operator uses TileLang `do_bench`. `profile` retries the latest **successful current** measurement without a new trial. Do not profile failed trials. If profiling is unavailable, state the limitation, do not invent a bottleneck, and only use benchmark-only exploration if consistent with the user's request.

## Stage 1: at least 10 rounds per group

After each round use NCU and unprofiled timings to choose the next group, search bounds and exploration rate. Interleave PTXAS and Schedule as needed. Track `phases.ptxas.rounds` and `phases.schedule.rounds` separately: extra rounds in one never substitute for the other. Narrow near promising values; when gains stall, broaden the space or test a different hypothesis instead of stopping early. Give the Bayesian optimizer several plausible choices when possible. Record the evidence and expected effect in `--reason`. Reserve pass edits for stage 2.

| NCU evidence to cross-check | Possible next experiment |
|---|---|
| `SpeedOfLight`: SM vs memory throughput; `LaunchStats`: waves, grid and block sizes | Distinguish low parallelism from saturation before changing scheduling. Small grids can limit attainable occupancy regardless of register count. |
| `Occupancy`: achieved vs theoretical, register/shared-memory block limits; `LaunchStats`: registers/thread and shared bytes | Try PTXAS register choices near an occupancy boundary, or reduce Schedule stages/buffer versions. Check spilling, eligible warps and actual latency; higher occupancy can lose. |
| `MemoryWorkloadAnalysis`: bandwidth, cache hits, local spills; `WarpStateStats`: long/short scoreboard or barrier stalls | Try Schedule coalescing, cache policy, `layout_cost_model`, `enable_async_copy` or buffering; Pipeline `VectorizeLoop` or `StorageRewrite`. Check whether stalls fall without excess traffic. |
| `SchedulerStats`: eligible/issued warps, no eligible; `ComputeWorkloadAnalysis`: IPC, SM busy and pipe utilization | Probe Schedule warp policy, `auto_max_step`, `auto_max_extent` or `unroll_local_access`; Pipeline `UnrollLoop`/`HoistIfThenElse`. Cross-check register pressure and whether issue starvation actually improves. |

Choose **one** action, then reassess. Example alternatives, not a sequence:

```bash
python "$wrapper" step ptxas --space '{"maxrregcount":[80,88,96,104]}' --reason 'Register-limited blocks; test a lower cap while checking spills'
python "$wrapper" step schedule --space '{"pipeline_stage":[[0,0,1],[0,0,2],[0,0,3]],"coalesced_width":[4,8]}' --reason 'Long scoreboard stalls; overlap global loads'
python "$wrapper" step schedule --space '{"auto_max_step":[16,32,64],"unroll_local_access":[false,true]}' --reason 'Few eligible warps; test instruction-level parallelism'
```

- `--space` maps dial names to lists of choices; a singleton pins a value. Unlisted dials stay at the cumulative winner, including `None`. Omit `--space` for the group's full generated space. See `_dimensions` and `_search_space` in [autodial.py](scripts/autodial.py) for supported values. Use nested lists for `pipeline_stage` and `pipeline_order` (one element per loop statement; order is a zero-based permutation), and objects for `per_buffer_cache_policy`.
- [bayes.py](scripts/bayes.py) rebuilds the Gaussian process from matching measured configurations, penalizes failures and avoids duplicates. `--explore` (default `0.15`) gives a chance of a random unseen proposal within the bounds or outside the preferred Pipeline passes. Broaden or change a narrow/exhausted space deliberately. Do not repeat failed configurations blindly.
- Each `step` validates, compiles/runs the original checks, measures and automatically profiles one successful candidate. `--no-profile` defers NCU; use `profile` before another step if needed. NCU errors do not replace timings or undo valid results. Inspect the recorded failure before continuing after a compiler, correctness, timeout or marker error.

Only after **both** groups reach 10 rounds may you end stage 1. These are minimums, not stopping targets: continue exploring either group while NCU or timing evidence warrants it and budget permits. Switch when further gains look unlikely or only the 10 Pipeline attempts remain. Explain why in `--reason`:

```bash
python "$wrapper" begin-pipeline --reason 'Register caps increased spills and buffering gains are within measurement noise'
```

This **irreversible** transition saves the best validated PTXAS/Schedule pair (not necessarily the last trial) in `phases.pipeline.frozen_best` and the wrapper before measuring and profiling a fresh default Pipeline control. `step pipeline` is rejected before this transition; PTXAS and Schedule steps are rejected afterward, even on resume. Use `status` to check progress. If interrupted after locking but before recording the control, resume with `begin-pipeline`. If an old session lacks the required budget, locked too early or has Pipeline trials without a locked winner, preserve the record and start a new experiment.

## Stage 2: at least 10 Pipeline search rounds

Inspect the control first. It has `round: null` and consumes no candidate budget. If it fails, inspect the error; the optimizer uses the validated stage 1 timing for the **same** frozen dials, never a different pair. Each subsequent `step pipeline` proposes one pass configuration. Track `phases.pipeline.rounds`, not the trial count or experiment ID.

```bash
python "$wrapper" step pipeline --focus VectorizeLoop --focus UnrollLoop --reason 'Low issue rate after coalescing; probe loop lowering'
```

Inspect the current pass sequences with `python .agents/skills/autodial-tuning/scripts/pipeline.py` or `--stage optimization --check TirSimplify --expected 2`. Compiler passes are separate from Schedule loop annotations. Use repeated `--focus PASS` to prioritize editable occurrences; omit it to explore broadly. [pipeline.py](scripts/pipeline.py) supports legal adjacent swaps, toggles, argument changes, insertion, deletion and repetition, including combinations. Keep validation, required lowering, host/device split and synchronization boundaries intact.

For each `step pipeline`, use the last NCU report and timing to explain `--reason` and reconsider `--focus`. Before 10 rounds, change focus or broaden the search on stagnation rather than stopping. After 10, continue while NCU or timing evidence suggests useful edits and budget permits. Keep room for exploration: focus is a preference, not a whitelist, and `--explore` defaults to `0.15`. Check failures before choosing another edit. If profiling was deferred, use `profile` before the next decision when available.

The search renders changed stages from compiler defaults and injects them through `dials["pipeline"]`. Compare `edits`, `default_experiment` and `speedup_vs_default`. A joint win does not establish that any individual edit is faster.

## Stop and report

Check `python "$wrapper" status`. Once all three groups have at least 10 rounds, use `python "$wrapper" finish --reason '...'` when further exploration is no longer justified. Reaching the total budget finishes automatically; reaching round 10 alone does not. Both paths write the best validated combination to the wrapper. If no edit wins, keep the default Pipeline with the frozen pair.

Report the stage 1 stop reason and frozen winner, baseline and best means, total speedup, best configuration, wrapper and JSON paths. Include **all three groups**: actual attempts, failures, incremental speedup and latency reduction. Report Pipeline search progress separately from the default control. A group's factor multiplies `best_before_ms / historical_best_ms` over its visits, so interleaved gains are credited once; no gain is 1× / 0%. Explain the NCU evidence, uncertainty, regressions and any unprofiled results. Do not claim a speedup from counters alone.
