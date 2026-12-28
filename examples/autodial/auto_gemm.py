"""AutoDial wrapper for examples/gemm/example_gemm.py."""

import importlib.util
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
ROUNDS = {'ptxas': 20, 'tir': 40, 'schedule': 60, 'pipeline': 20}
REPEATS = 3
TIMEOUT_SECONDS = 300.0
SEED = 0


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'ptxas': {'register-usage-level': None,
               'force-load-cache': None,
               'force-store-cache': None,
               'opt-level': None,
               'maxrregcount': None},
     'tir': {'auto_max_step': 128,
             'auto_max_extent': 0,
             'unroll_local_access': False,
             'layout_cost_model': 'register-count',
             'enable_async_copy': True},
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
                  'per_buffer_cache_policy': {'A': 'evict_first', 'B': 'evict_normal', 'C': 'evict_first'}},
     'pipeline': {'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,StorageRewrite,LoopUnswitching,UnrollLoop,RenormalizeSplitPattern,TirSimplify,HoistIfThenElse(variant="basic"),RemoveNoOp,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice',
                  'epilogue': 'MarkCudaSyncCalls(have_pdl),AnnotateReadOnlyParams,MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,disable_reuse=disable_reuse),InjectFenceProxy,ThreadSync(["shared","shared.dyn"]),InjectTcgen05Fence,MergeIfStmt,MergeIfStmt,CommonSubexprElim,AnnotateWarpGroupRegAlloc,MakePackedAPI,Simplify,LowerDeviceKernelLaunch,PersistThreadblock'}}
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
    function = getattr(_load_source(), ENTRYPOINT)
    return function(dials=saved_config() if dials is None else dials)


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
        pipeline_focus=("VectorizeLoop", "UnrollLoop"),
    )


if __name__ == "__main__":
    _run_tuning()
