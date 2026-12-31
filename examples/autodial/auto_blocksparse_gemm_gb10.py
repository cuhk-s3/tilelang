"""AutoDial wrapper for examples/blocksparse_gemm/example_blocksparse_gemm.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/blocksparse_gemm/example_blocksparse_gemm.py').resolve()
OPERATOR = 'blocksparse_gemm_gb10'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('A', 'B', 'BlockMask', 'C')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'pipeline': {'epilogue': 'MarkCudaSyncCalls(have_pdl),AnnotateReadOnlyParams,MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,align_bytes=32,disable_reuse=disable_reuse),InjectFenceProxy,ThreadSync(["shared","shared.dyn"]),InjectTcgen05Fence,MergeIfStmt,CommonSubexprElim,AnnotateWarpGroupRegAlloc,MakePackedAPI,Simplify,LowerDeviceKernelLaunch,PersistThreadblock',
                  'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,StorageRewrite,LoopUnswitching,TirSimplify,UnrollLoop,RenormalizeSplitPattern,TirSimplify,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'},
     'ptxas': {'force-load-cache': None,
               'force-store-cache': None,
               'maxrregcount': 192,
               'opt-level': None,
               'register-usage-level': 10},
     'schedule': {'auto_max_extent': None,
                  'auto_max_step': 16,
                  'buffer_reuse': None,
                  'buffer_versions': None,
                  'coalesced_width': 32,
                  'enable_async_copy': True,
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
                  'unroll_local_access': False}}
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
    module.blocksparse_matmul.jit_impl = with_dials(module.blocksparse_matmul.jit_impl, saved_config() if dials is None else dials)
    torch.manual_seed(42)
    left = torch.randn(1024, 1024).cuda().half()
    right = torch.randn(1024, 1024).cuda().half()
    blocks = module.DEFAULT_BLOCK_M, module.DEFAULT_BLOCK_N, module.DEFAULT_BLOCK_K
    mask = torch.rand(tuple(1024 // size for size in blocks)).cuda() > 0.5
    result = module.blocksparse_matmul(
        left, right, mask, *blocks, module.DEFAULT_NUM_STAGES, module.DEFAULT_THREAD_NUM, module.DEFAULT_ENABLE_RASTERIZATION
    )
    torch.testing.assert_close(result, module.ref_program(left, right, mask, *blocks), rtol=1e-2, atol=1e-2)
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
