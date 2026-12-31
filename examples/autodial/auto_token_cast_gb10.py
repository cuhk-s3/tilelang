"""AutoDial wrapper for examples/cast/example_per_token_cast_to_fp8.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/cast/example_per_token_cast_to_fp8.py').resolve()
OPERATOR = 'token_cast_gb10'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('X', 'X_fp8', 'X_amax')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'ptxas': {'force-load-cache': 'lu',
               'force-store-cache': 'wt',
               'maxrregcount': 16,
               'opt-level': 3,
               'register-usage-level': 3},
     'schedule': {'auto_max_extent': None,
                  'auto_max_step': None,
                  'buffer_reuse': None,
                  'buffer_versions': None,
                  'coalesced_width': None,
                  'enable_async_copy': None,
                  'epilogue_fusion': None,
                  'gemm_warp_policy': None,
                  'hoist_invariant_load': None,
                  'layout_cost_model': None,
                  'loop_fusion': None,
                  'loop_interchange': None,
                  'per_buffer_cache_policy': None,
                  'pipeline_order': None,
                  'pipeline_stage': None,
                  'prefer_instruction': None,
                  'reduction_fusion': None,
                  'reuse_predicate': None,
                  'synchronization': None,
                  'tile_grouping': None,
                  'unroll_local_access': None}}
    # AUTODIAL_CONFIG_END
    return config


def _load_source():
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(1, str(SOURCE_FILE.parent))
    spec = importlib.util.spec_from_file_location(f"autodial_source_{SOURCE_FILE.stem}", SOURCE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load operator source: {SOURCE_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(dials=None):
    import torch
    from tilelang.profiler import do_bench
    from examples.autodial.checked_bench import with_dials

    module = _load_source()
    cast = with_dials(module.per_token_cast_to_fp8, saved_config() if dials is None else dials)
    inputs = torch.randn(8192, 8192, device="cuda", dtype=torch.float32)
    values, scales = cast(inputs, 8)
    ref_values, ref_scales = module.ref_program(inputs)
    module.torch_assert_close(values.float(), ref_values.float(), rtol=0.01, atol=0.01)
    module.torch_assert_close(scales, ref_scales, rtol=0.01, atol=0.01)
    return do_bench(lambda: cast(inputs, 8), backend="cupti")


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
