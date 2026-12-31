"""AutoDial wrapper for examples/cast/example_group_per_split_token_cast_to_fp8.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/cast/example_group_per_split_token_cast_to_fp8.py').resolve()
OPERATOR = 'group_cast_gb10'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('X', 'batch_sizes', 'X_fp8', 'X_amax')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'pipeline': {'epilogue': 'MarkCudaSyncCalls(have_pdl),AnnotateReadOnlyParams,MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,disable_reuse=disable_reuse),InjectFenceProxy,ThreadSync(["shared","shared.dyn"]),InjectTcgen05Fence,MergeIfStmt,MergeIfStmt,CommonSubexprElim,AnnotateWarpGroupRegAlloc,MakePackedAPI,Simplify(simplify_arguments=True),LowerDeviceKernelLaunch,PersistThreadblock',
                  'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,Simplify,VectorizeLoop,StorageRewrite,UnrollLoop,RenormalizeSplitPattern,TirSimplify,RemoveNoOp,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'},
     'ptxas': {'force-load-cache': 'ca',
               'force-store-cache': 'cg',
               'maxrregcount': 232,
               'opt-level': 3,
               'register-usage-level': 1},
     'schedule': {'auto_max_extent': 16,
                  'auto_max_step': 512,
                  'buffer_reuse': 'standard',
                  'buffer_versions': 3,
                  'coalesced_width': 32,
                  'enable_async_copy': True,
                  'epilogue_fusion': False,
                  'gemm_warp_policy': 2,
                  'hoist_invariant_load': True,
                  'layout_cost_model': 'io-aware',
                  'loop_fusion': False,
                  'loop_interchange': True,
                  'per_buffer_cache_policy': {'X': 'evict_first',
                                              'X_amax': 'evict_first',
                                              'X_fp8': 'evict_normal',
                                              'batch_sizes': 'evict_last'},
                  'pipeline_order': [0],
                  'pipeline_stage': [0],
                  'prefer_instruction': 'cp_async',
                  'reduction_fusion': True,
                  'reuse_predicate': False,
                  'synchronization': 'auto',
                  'tile_grouping': 8,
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
    from examples.autodial.checked_bench import with_dials

    module = _load_source()
    module.group_per_split_token_cast_to_fp8 = with_dials(module.group_per_split_token_cast_to_fp8, saved_config() if dials is None else dials)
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
