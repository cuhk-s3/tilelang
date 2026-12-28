"""AutoDial wrapper for examples/gemm/example_gemm.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/gemm/example_gemm.py').resolve()
OPERATOR = 'gemm_pipeline'
ENTRYPOINT = 'main'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('A', 'B', 'C')
ROUNDS = {'ptxas': 0, 'tir': 0, 'schedule': 0, 'pipeline': 20}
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


def saved_config():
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
                  'per_buffer_cache_policy': None},
     'pipeline': {'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,Simplify,VectorizeLoop(enable_vectorize=False),RemoveNoOp,StorageRewrite,LoopUnswitching,UnrollLoop,RenormalizeSplitPattern,TirSimplify,RemoveNoOp,RemoveNoOp,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'}}
    # AUTODIAL_CONFIG_END
    return config


def _load_source():
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SOURCE_FILE.parent))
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
