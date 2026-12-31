"""AutoDial wrapper for examples/convolution/example_convolution.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/convolution/example_convolution.py').resolve()
OPERATOR = 'convolution_gb10_full'
ENTRYPOINT = 'run_regression_perf'
PIPELINE_LENGTH = 3
BUFFER_NAMES = ('data', 'kernel', 'kernel_flat', 'out', 'out_flat')


sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SCRIPTS_DIR))
_current_pythonpath = os.environ.get("PYTHONPATH")
_pythonpath = [str(REPO_ROOT)]
if _current_pythonpath:
    _pythonpath.append(_current_pythonpath)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath)


def saved_config():
    # AUTODIAL_CONFIG_START
    config = {'pipeline': {'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,TirSimplify,RemoveNoOp,VectorizeLoop,StorageRewrite,LoopUnswitching,UnrollLoop,RenormalizeSplitPattern,TirSimplify,RemoveNoOp,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'},
     'ptxas': {'force-load-cache': 'ca',
               'force-store-cache': None,
               'maxrregcount': None,
               'opt-level': None,
               'register-usage-level': None},
     'schedule': {'auto_max_extent': None,
                  'auto_max_step': 64,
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
                  'pipeline_order': [0, 2, 1],
                  'pipeline_stage': [0, 0, 1],
                  'prefer_instruction': 'cp_async',
                  'reduction_fusion': None,
                  'reuse_predicate': None,
                  'synchronization': None,
                  'tile_grouping': None,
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
    import tilelang

    module = _load_source()
    active_dials = saved_config() if dials is None else dials
    module.convolution = tilelang.jit(dials=active_dials)(module.convolution.func.orig_func)
    module.main(argv=[])
    return getattr(module, ENTRYPOINT)(argv=[])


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
