"""AutoDial wrapper for examples/deepseek_nsa/example_tilelang_nsa_bwd.py."""

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/deepseek_nsa/example_tilelang_nsa_bwd.py').resolve()
OPERATOR = 'nsa_bwd_gb10'
ENTRYPOINT = 'tilelang_kernel_bwd_dqkv'
PIPELINE_LENGTH = 2
BUFFER_NAMES = ('Q', 'K', 'V', 'LSE_slc', 'Delta_slc', 'DO_slc', 'DQ', 'DK', 'DV', 'BlockMask')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'ptxas': {'force-load-cache': None,
               'force-store-cache': None,
               'maxrregcount': None,
               'opt-level': None,
               'register-usage-level': None},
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


def main(dials=None):
    from examples.autodial.checked_bench import checked_nsa_script

    return checked_nsa_script(SOURCE_FILE, ENTRYPOINT, saved_config() if dials is None else dials)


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
