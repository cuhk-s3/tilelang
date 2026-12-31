"""AutoDial wrapper for examples/deepseek_v32/topk_selector.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/deepseek_v32/topk_selector.py').resolve()
OPERATOR = 'v32_topk_gb10'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('input', 'index', 'starts', 'ends', 'workspace')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'pipeline': {'epilogue': 'MarkCudaSyncCalls(have_pdl),AnnotateReadOnlyParams,MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,align_bytes=32,disable_reuse=disable_reuse),InjectFenceProxy,ThreadSync(["shared","shared.dyn"]),InjectTcgen05Fence,MergeIfStmt,MergeIfStmt,CommonSubexprElim,AnnotateWarpGroupRegAlloc,MakePackedAPI,Simplify(simplify_arguments=True),LowerDeviceKernelLaunch,PersistThreadblock',
                  'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,StorageRewrite,LoopUnswitching,UnrollLoop,RenormalizeSplitPattern,TirSimplify,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'},
     'ptxas': {'force-load-cache': 'ca',
               'force-store-cache': None,
               'maxrregcount': 72,
               'opt-level': None,
               'register-usage-level': None},
     'schedule': {'auto_max_extent': 64,
                  'auto_max_step': 512,
                  'buffer_reuse': 'off',
                  'buffer_versions': 4,
                  'coalesced_width': 1,
                  'enable_async_copy': True,
                  'epilogue_fusion': False,
                  'gemm_warp_policy': 0,
                  'hoist_invariant_load': True,
                  'layout_cost_model': 'register-count',
                  'loop_fusion': False,
                  'loop_interchange': True,
                  'per_buffer_cache_policy': {'ends': 'evict_normal',
                                              'index': 'evict_last',
                                              'input': 'evict_last',
                                              'starts': 'evict_normal',
                                              'workspace': 'evict_first'},
                  'pipeline_order': [0],
                  'pipeline_stage': [3],
                  'prefer_instruction': 'sync',
                  'reduction_fusion': True,
                  'reuse_predicate': True,
                  'synchronization': 'deduplicate',
                  'tile_grouping': 8,
                  'unroll_local_access': True}}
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
    module.tl_topk_impl = with_dials(module.tl_topk_impl, saved_config() if dials is None else dials)
    torch.manual_seed(1)
    inputs = torch.randn(64, 32768, dtype=torch.float32).cuda()
    starts = torch.zeros(64, dtype=torch.int32).cuda()
    ends = torch.ones(64, dtype=torch.int32).cuda() * 32768
    indices = module.tl_topk(inputs, starts, ends, 2048)
    reference = torch.topk(inputs, 2048, dim=-1).indices
    torch.testing.assert_close(indices.long().sort().values, reference.sort().values, rtol=0, atol=0)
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
