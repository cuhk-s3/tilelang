"""AutoDial wrapper for examples/grouped_gemm/example_grouped_gemm_bwd.py."""

import importlib.util
import os
import sys
from functools import partial
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/grouped_gemm/example_grouped_gemm_bwd.py').resolve()
OPERATOR = 'grouped_gemm_bwd_gb10'
ENTRYPOINT = 'run_tilelang_grouped_gemm'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('A', 'B', 'C', 'batch_sizes', 'batch_offsets')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'pipeline': {'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,RemoveNoOp,StorageRewrite,LoopUnswitching,UnrollLoop,RenormalizeSplitPattern,TirSimplify,RemoveNoOp,Simplify,HoistIfThenElse(variant="basic"),VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice',
                  'tile_lowering': 'AutoWarpSpecialization,MaterializeWSSchedule,ProducerConsumerWarpSpecialized,LowerBlackwell2SM,IfStmtBinding,UnrollLoop,Simplify,PipelinePlanning,InjectSoftwarePipeline,Simplify,LayoutInference,ReducerPlanAndMaterialize,LayoutVisual,LowerTileOp,VerifyReducerConsumed,LowerL2Persistent,DecoupleTypeCast,LegalizeVectorizedLoop,LegalizeSafeMemoryAccess,LowerAccessPtr,Simplify,Simplify,HoistNonRestrictParams'},
     'ptxas': {'force-load-cache': 'cg',
               'force-store-cache': 'wt',
               'maxrregcount': None,
               'opt-level': None,
               'register-usage-level': None},
     'schedule': {'auto_max_extent': None,
                  'auto_max_step': None,
                  'buffer_reuse': None,
                  'buffer_versions': None,
                  'coalesced_width': 8,
                  'enable_async_copy': False,
                  'epilogue_fusion': None,
                  'gemm_warp_policy': 0,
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
                  'tile_grouping': 8,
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
    """Validate forward and dB with the example, then time only the checked dB call."""
    import tilelang
    from tilelang.profiler import do_bench

    module = _load_source()
    original = module.grouped_gemm_bwd
    backward = tilelang.jit(pass_configs=original.pass_configs, dials=saved_config() if dials is None else dials)(original.func.orig_func)
    checked_call = None

    def capture_backward(*args, **kwargs):
        nonlocal checked_call
        checked_call = partial(backward, *args, **kwargs)
        return checked_call()

    module.grouped_gemm_bwd = capture_backward
    getattr(module, ENTRYPOINT)([64, 128], 8192, 8192, block_M=64, block_N=128, block_K=64, num_stages=2, threads=256)
    if checked_call is None:
        raise RuntimeError("The example did not run grouped_gemm_bwd")
    return do_bench(checked_call)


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
