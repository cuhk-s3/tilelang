"""AutoDial wrapper for examples/deep_select/example_deep_select.py."""

import importlib.util
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".agents/skills/autodial-tuning/scripts"
SOURCE_FILE = (REPO_ROOT / 'examples/deep_select/example_deep_select.py').resolve()
OPERATOR = 'deep_select_gb10'
ENTRYPOINT = 'prepare_deep_select'
PIPELINE_LENGTH = 1
BUFFER_NAMES = ('X', 'InputIndex', 'Values', 'Indices')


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
                  'optimization': 'LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,StorageRewrite,LoopUnswitching,TirSimplify,UnrollLoop,RenormalizeSplitPattern,TirSimplify,RemoveNoOp,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice'},
     'ptxas': {'force-load-cache': None,
               'force-store-cache': 'wb',
               'maxrregcount': 96,
               'opt-level': None,
               'register-usage-level': 2},
     'schedule': {'auto_max_extent': 8,
                  'auto_max_step': 64,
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
    from benchmark_deep_select import ensure_exclusive_gpu, measure

    module._register_topk = with_dials(module._register_topk, saved_config() if dials is None else dials)
    torch.manual_seed(20260928)
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    ensure_exclusive_gpu(gpu_uuid)
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
    inputs = torch.randn(6, 131072, device="cuda", dtype=torch.bfloat16)
    run = module.prepare_deep_select(inputs, 512, strategy="auto", index_dtype=torch.int64)
    if run.configuration["strategy"] != "hierarchical" or len(run.stages) != 2:
        raise RuntimeError(f"Expected two register-selection launches, got {run.configuration}")
    values, indices = run()
    torch.testing.assert_close(values.sort().values, inputs.topk(512).values.sort().values, rtol=0, atol=0)
    torch.testing.assert_close(values, inputs.gather(1, indices), rtol=0, atol=0)
    ordered = indices.sort().values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()

    merge, arguments = run.stages[-1]
    with torch.cuda.nvtx.range("AutoDialBenchmark"):
        merge(*arguments)
    latency_us = measure(run, cold=False, samples=9, flush=flush)
    ensure_exclusive_gpu(gpu_uuid)
    return latency_us / 1000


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
