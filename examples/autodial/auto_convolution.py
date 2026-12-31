"""AutoDial wrapper for examples/convolution/example_convolution.py."""

import importlib.util
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/convolution/example_convolution.py').resolve()
OPERATOR = 'convolution'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('data', 'kernel', 'out')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


# AUTODIAL_CONFIG_START
config = {'ptxas': {'register-usage-level': 9,
           'force-load-cache': 'ca',
           'force-store-cache': 'wt',
           'opt-level': 2,
           'maxrregcount': 104},
 'schedule': {'coalesced_width': 32,
              'prefer_instruction': 'sync',
              'gemm_warp_policy': 0,
              'pipeline_stage': [1, 1, 1],
              'pipeline_order': [0, 1, 2],
              'tile_grouping': 1,
              'synchronization': 'conservative',
              'buffer_reuse': 'off',
              'loop_interchange': False,
              'hoist_invariant_load': False,
              'reuse_predicate': False,
              'epilogue_fusion': True,
              'loop_fusion': False,
              'reduction_fusion': False,
              'buffer_versions': 2,
              'auto_max_step': None,
              'auto_max_extent': None,
              'unroll_local_access': None,
              'layout_cost_model': None,
              'enable_async_copy': None,
              'per_buffer_cache_policy': {'data': 'evict_first', 'kernel': 'evict_last', 'out': 'evict_last'}}}
# AUTODIAL_CONFIG_END


def _load_source():
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(1, str(SOURCE_FILE.parent))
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
    module = _load_source()
    active_dials = _active_config() if dials is None else dials
    import tilelang

    module.convolution = tilelang.jit(dials=active_dials)(module.convolution.func.orig_func)
    module.main(argv=[])
    function = getattr(module, ENTRYPOINT)
    return function(argv=[])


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
    )


if __name__ == "__main__":
    if os.environ.get("AUTODIAL_BENCHMARK_ONLY") == "1":
        _run_benchmark()
    else:
        _run_tuning()
