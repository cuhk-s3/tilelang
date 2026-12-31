"""AutoDial wrapper for examples/blocksparse_attention/example_tilelang_block_sparse_attn.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/blocksparse_attention/example_tilelang_block_sparse_attn.py').resolve()
OPERATOR = 'blocksparse_attn_gb10'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('Q', 'K', 'V', 'BlockSparseMask', 'Output')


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
               'force-store-cache': 'cs',
               'maxrregcount': 128,
               'opt-level': 3,
               'register-usage-level': 10},
     'schedule': {'auto_max_extent': None,
                  'auto_max_step': None,
                  'buffer_reuse': None,
                  'buffer_versions': None,
                  'coalesced_width': 8,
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
                  'prefer_instruction': 'cp_async',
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
    from examples.autodial.checked_bench import with_dials

    module = _load_source()
    module.blocksparse_flashattn = with_dials(module.blocksparse_flashattn, saved_config() if dials is None else dials)
    torch.manual_seed(0)
    query, key, value = [torch.randn(1, 32, 256, 64, device="cuda", dtype=torch.float16) for _ in range(3)]
    scores = torch.randn(1, 32, 4, 4, device="cuda", dtype=torch.bfloat16)
    scores[..., 0] = 100
    mask = module.get_sparse_attn_mask_from_topk(scores, topk=2)
    kernel = module.blocksparse_flashattn(1, 32, 256, 64, 4, is_causal=True)
    output = kernel(query, key, value, mask)
    full_mask = torch.kron(mask.float(), torch.ones(64, 64, device="cuda")).bool().tril()
    logits = torch.einsum("bhsd,bhtd->bhst", query, key) / 8
    probs = torch.softmax(logits.masked_fill(~full_mask, float("-inf")), dim=-1)
    torch.testing.assert_close(output, torch.einsum("bhst,bhtd->bhsd", probs, value), atol=1e-2, rtol=1e-2)
    return module.run_regression_perf()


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
