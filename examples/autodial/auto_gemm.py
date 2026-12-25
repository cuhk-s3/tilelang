"""AutoDial wrapper for examples/gemm/example_gemm.py."""

import importlib.util
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/gemm/example_gemm.py').resolve()
OPERATOR = 'gemm'
ENTRYPOINT = 'main'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('A', 'B', 'C')
ROUNDS = {"ptxas": 20, "tir": 40, "schedule": 60}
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


# AUTODIAL_CONFIG_START
config = {'ptxas': {'register-usage-level': None,
           'force-load-cache': None,
           'force-store-cache': None,
           'opt-level': None,
           'maxrregcount': None},
 'tir': {'auto_max_step': None,
         'auto_max_extent': None,
         'unroll_local_access': None,
         'layout_cost_model': None,
         'enable_async_copy': None},
 'schedule': {'num_stages': 6,
              'coalesced_width': 32,
              'prefer_instruction': 'sync',
              'gemm_warp_policy': 0,
              'pipeline_stage': [0, 2, 3],
              'pipeline_order': [1, 2, 0],
              'tile_grouping': 4,
              'synchronization': 'deduplicate',
              'buffer_reuse': 'aggressive',
              'loop_interchange': True,
              'hoist_invariant_load': False,
              'reuse_predicate': False,
              'epilogue_fusion': True,
              'loop_fusion': False,
              'reduction_fusion': True,
              'buffer_versions': 1,
              'per_buffer_cache_policy': {'A': 'evict_first', 'B': 'evict_normal', 'C': 'evict_first'}}}
# AUTODIAL_CONFIG_END


def _load_source():
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SOURCE_FILE.parent))
    spec = importlib.util.spec_from_file_location(f"autodial_source_{SOURCE_FILE.stem}", SOURCE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load operator source: {SOURCE_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _active_config():
    raw = os.environ.get("AUTODIAL_CONFIG_JSON")
    return config if not raw else json.loads(raw)


def main(dials=None):
    function = getattr(_load_source(), ENTRYPOINT)
    return function(dials=_active_config() if dials is None else dials)


def _run_benchmark():
    latency = main()
    print(f"AUTODIAL_LATENCY_MS={float(latency):.9f}")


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
    )


if __name__ == "__main__":
    if os.environ.get("AUTODIAL_BENCHMARK_ONLY") == "1":
        _run_benchmark()
    else:
        _run_tuning()
