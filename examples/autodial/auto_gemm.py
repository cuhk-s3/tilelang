"""AutoDial wrapper for examples/gemm/example_gemm.py."""

import importlib.util
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = (REPO_ROOT / 'examples/gemm/example_gemm.py').resolve()
ENTRYPOINT = 'main'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('A', 'B', 'C')


# AUTODIAL_CONFIG_START
config = {'ptxas': {'register-usage-level': 9,
           'force-load-cache': 'ca',
           'force-store-cache': 'wt',
           'opt-level': 2,
           'maxrregcount': 104},
 'tir': {'auto_max_step': None,
         'auto_max_extent': None,
         'unroll_local_access': None,
         'layout_cost_model': None,
         'enable_async_copy': None},
 'schedule': {'num_stages': None,
              'coalesced_width': None,
              'prefer_instruction': None,
              'gemm_warp_policy': None,
              'pipeline_stage': None,
              'pipeline_order': None,
              'tile_grouping': None,
              'synchronization': None,
              'buffer_reuse': None,
              'loop_interchange': None,
              'hoist_invariant_load': None,
              'reuse_predicate': None,
              'epilogue_fusion': None,
              'loop_fusion': None,
              'reduction_fusion': None,
              'buffer_versions': None,
              'per_buffer_cache_policy': None}}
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


if __name__ == "__main__":
    latency = main()
    print(f"AUTODIAL_LATENCY_MS={float(latency):.9f}")
