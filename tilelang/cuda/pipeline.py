from __future__ import annotations

import ast
import inspect
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from tvm import IRModule, s_tir, tirx
from tvm.target import Target
from tvm.tirx import PrimFunc, SBlock
from tvm.tirx.stmt_functor import post_order_visit

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    get_buffer_reuse,
    should_enable_race_check,
)
from tilelang.contrib.nvcc import (
    get_target_compute_version,
    have_mbarrier,
    have_pdl,
    have_tma,
)
from tilelang.cuda.compile_options.schedule import LOOP_REWRITE_OPTIONS


def allow_warp_specialized(target: Target) -> bool:
    # Avoid importing jit.adapter.utils at module import time.
    from tilelang.jit.adapter.utils import is_cuda_target

    return is_cuda_target(target) and have_tma(target)


def module_has_tma(mod: IRModule) -> bool:
    """Check if any function in the module was lowered with TMA operations.

    This reads the ``tl.has_tma`` attribute set by ``LowerTileOp`` during
    ``LowerAndLegalize``, which is the source of truth for whether TMA
    copies were actually generated.
    """
    return any(func.attrs and func.attrs.get("tl.has_tma", False) for _, func in mod.functions.items())


def _module_has_shared_barrier(mod: IRModule) -> bool:
    """Whether any function allocates a shared.barrier / shared.cluster_barrier
    buffer (i.e. uses ``T.alloc_barrier``).
    """
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, SBlock):
            for buffer in node.alloc_buffers:
                if buffer.scope() in ("shared.barrier", "shared.cluster_barrier"):
                    found = True

    for _, func in mod.functions.items():
        if isinstance(func, PrimFunc):
            post_order_visit(func.body, visit)
    return found


def get_default_pipeline() -> dict[str, str]:
    """Return fresh, editable CUDA stage strings in lowering order.

    Passes accept positional and keyword literals. The names target, have_pdl,
    aggressive_merge and disable_reuse are resolved at the pass's execution
    site. Conditional passes remain conditional even when moved or repeated.
    Simplify is TileLang's simplifier; TirSimplify is TVM's.

    Record TMA provenance before simplification, check buffer initialization
    in source order, and strip irregular pipeline loops before warp splitting
    so a loop exit cannot skip a required barrier. Layout inference must see
    the final pipelined structure and the Blackwell 2-CTA annotation. Optimize
    multidimensional loops before flattening, then configure index widths.
    Shared allocations are merged after the host/device split; TCGEN05 fences
    and predicate reuse rely on completed synchronization analysis.
    """
    return {
        "prologue": (
            "BindTarget(target),MaterializeKernelLaunch(lower_thread_binding=True,default_threads=128),"
            "TileGrouping,ApplyScheduleConfig,AnnotateDeviceBoundTmaCopies,AddWrapperForSingleBufStore,"
            "LegalizeNegativeIndex,VerifyParallelLoop,InjectAssumes,Simplify,CanonicalizeLegacyReducer,"
            "VerifyReducerEpoch,VerifyBufferInit,DisablePipelineForIrregularLoop"
        ),
        "tile_lowering": (
            "AutoWarpSpecialization,MaterializeWSSchedule,ProducerConsumerWarpSpecialized,LowerBlackwell2SM,"
            "IfStmtBinding,UnrollLoop,Simplify,PipelinePlanning,InjectSoftwarePipeline,Simplify,"
            "LayoutInference,ReducerPlanAndMaterialize,LayoutVisual,LowerTileOp,VerifyReducerConsumed,"
            "LowerL2Persistent,DecoupleTypeCast,LegalizeVectorizedLoop,LegalizeSafeMemoryAccess,"
            "LowerAccessPtr,Simplify,HoistNonRestrictParams"
        ),
        "optimization": (
            "LowerSharedTmem,PlanAndUpdateBufferAllocationLocation,LowerSharedBarrier,FuseMBarrierArriveExpectTx,"
            "HoistGlobalBufferAllocations,LowerOpaqueBlock,Simplify,OptimizeScheduleLoops,NarrowDataType(32),"
            "FlattenBuffer,ConfigIndexBitwidth,TirSimplify,VectorizeLoop,StorageRewrite,LoopUnswitching,UnrollLoop,"
            "RenormalizeSplitPattern,TirSimplify,RemoveNoOp,HoistIfThenElse,VerifyMemory,AnnotateEntryFunc,"
            "InferFragment,LowerThreadAllreduce,LowerLDGSTG,LowerHopperIntrin,AnnotateDeviceRegions,SplitHostDevice"
        ),
        "epilogue": (
            "MarkCudaSyncCalls(have_pdl),AnnotateReadOnlyParams,"
            "MergeSharedMemoryAllocations(enable_aggressive_merge=aggressive_merge,disable_reuse=disable_reuse),"
            'InjectFenceProxy,ThreadSync(["shared","shared.dyn"]),InjectTcgen05Fence,MergeIfStmt,CommonSubexprElim,'
            "AnnotateWarpGroupRegAlloc,MakePackedAPI,Simplify,LowerDeviceKernelLaunch,PersistThreadblock"
        ),
    }


class _PassCall(NamedTuple):
    name: str
    factory: Callable
    args: list[Any]
    kwargs: dict[str, Any]


def _layout_visual():
    def visualize(mod):
        LayoutVisual(mod)
        return mod

    return visualize


def _pass_factories() -> dict[str, Callable]:
    factories = {
        name: factory
        for module in (tilelang.transform, tilelang.cuda.transform)
        for name, factory in vars(module).items()
        if name[0].isupper() and inspect.isfunction(factory)
    }
    factories.update(
        LayoutVisual=_layout_visual,
        BindTarget=tirx.transform.BindTarget,
        NarrowDataType=tirx.transform.NarrowDataType,
        TirSimplify=tirx.transform.Simplify,
        RenormalizeSplitPattern=s_tir.transform.RenormalizeSplitPattern,
        RemoveNoOp=tirx.transform.RemoveNoOp,
        HoistIfThenElse=s_tir.transform.HoistIfThenElse,
        VerifyMemory=tirx.transform.VerifyMemory,
        AnnotateEntryFunc=tirx.transform.AnnotateEntryFunc,
        InferFragment=s_tir.transform.InferFragment,
        CommonSubexprElim=tirx.transform.CommonSubexprElim,
    )
    return factories


def _argument(node: ast.expr):
    if isinstance(node, ast.Name) and node.id in ("target", "have_pdl", "aggressive_merge", "disable_reuse"):
        return node
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected a literal or pipeline argument, got {ast.unparse(node)!r}") from exc


def parse_pipeline_stage(sequence: str) -> list[_PassCall]:
    """Parse comma-separated pass names/calls without executing input or constructing passes."""
    if not isinstance(sequence, str):
        raise TypeError("Pipeline stage must be a string")
    try:
        body = ast.parse(f"[{sequence}]", mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid pipeline syntax: {exc.msg}") from exc
    if not isinstance(body, ast.List):
        raise ValueError("Expected a comma-separated pass sequence")
    factories = _pass_factories()
    calls = []
    for node in body.elts:
        func = node.func if isinstance(node, ast.Call) else node
        if not isinstance(func, ast.Name) or func.id not in factories:
            raise ValueError(f"Unknown pipeline pass {ast.unparse(func)!r}")
        factory = factories[func.id]
        args, kwargs = [], {}
        if isinstance(node, ast.Call):
            args = [_argument(arg) for arg in node.args]
            for keyword in node.keywords:
                if keyword.arg is None or keyword.arg in kwargs:
                    raise ValueError(f"Invalid or repeated keyword in {func.id}")
                kwargs[keyword.arg] = _argument(keyword.value)
        try:
            inspect.signature(factory).bind(*args, **kwargs)
        except TypeError as exc:
            raise ValueError(f"Invalid arguments for {func.id}: {exc}") from exc
        calls.append(_PassCall(func.id, factory, args, kwargs))
    return calls


def normalize_pipeline(overrides: Mapping[str, str]) -> dict[str, str]:
    """Validate and snapshot only explicitly overridden stages for the JIT/cache."""
    if not isinstance(overrides, Mapping):
        raise TypeError("dials.pipeline must be a mapping")
    defaults = get_default_pipeline()
    result = {}
    for stage, sequence in overrides.items():
        if stage not in defaults:
            raise ValueError(f"Unknown pipeline stage {stage!r}; expected {', '.join(defaults)}")
        if sequence is not None:
            try:
                parse_pipeline_stage(sequence)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"dials.pipeline.{stage}: {exc}") from exc
            result[stage] = sequence
    return result


def _check_shared_barrier(mod: IRModule, target: Target) -> None:
    if not have_mbarrier(target) and _module_has_shared_barrier(mod):
        compute_version = get_target_compute_version(target)
        raise ValueError(
            f"T.alloc_barrier() requires sm_90 (Hopper) or later, but the current "
            f"target is sm_{compute_version.replace('.', '')} (compute capability "
            f"{compute_version}). Hardware mbarrier operations (Barrier type, "
            f"tl_shuffle_elect, fence_barrier_init) are not available on this "
            f"architecture. Use __syncthreads() or named barriers for pre-Hopper "
            f"targets."
        )


def _run_pipeline(mod: IRModule, target: Target, *, prologue_only: bool = False) -> IRModule:
    ctx = tilelang.transform.get_pass_context()
    stages = get_default_pipeline()
    for stage, sequence in ctx.config.get(tilelang.PassConfigKey.TL_PIPELINE, {}).items():
        if stage not in stages:
            raise ValueError(f"Unknown pipeline stage {stage!r}; expected {', '.join(stages)}")
        stages[stage] = sequence

    def resolve(value):
        if not isinstance(value, ast.Name):
            return value
        if value.id == "target":
            return target
        if value.id == "have_pdl":
            return have_pdl(target)
        reuse = get_buffer_reuse(ctx)
        return reuse == ("aggressive" if value.id == "aggressive_merge" else "off")

    for stage, sequence in stages.items():
        for name, factory, args, kwargs in parse_pipeline_stage(sequence):
            if name == "VerifyParallelLoop" and not should_enable_race_check(ctx):
                continue
            if name in (
                "AutoWarpSpecialization",
                "MaterializeWSSchedule",
                "ProducerConsumerWarpSpecialized",
                "AnnotateWarpGroupRegAlloc",
            ) and not allow_warp_specialized(target):
                continue
            if name == "LowerSharedBarrier":
                _check_shared_barrier(mod, target)
            if name == "FuseMBarrierArriveExpectTx" and not module_has_tma(mod):
                continue
            if name == "OptimizeScheduleLoops" and not any(ctx.config.get(key, False) for key in LOOP_REWRITE_OPTIONS):
                continue
            if name == "CommonSubexprElim" and not ctx.config.get(tilelang.PassConfigKey.TL_REUSE_PREDICATE, False):
                continue
            transform = factory(*(resolve(arg) for arg in args), **{key: resolve(value) for key, value in kwargs.items()})
            mod = transform(mod)
        if prologue_only and stage == "tile_lowering":
            break
    return mod


def CUDAPassPipelineBodyPrologue(mod: IRModule, target: Target) -> IRModule:
    """Run through tile lowering, preserving the existing pass visualizer boundary."""
    return _run_pipeline(mod, target, prologue_only=True)


def CUDAPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    return _run_pipeline(mod, target)


CUDA_PIPELINE = PassPipeline("cuda", CUDAPassPipelineBody)
