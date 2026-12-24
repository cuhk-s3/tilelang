"""CUDA scheduling dials must affect lowering and preserve explicit APIs."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.cuda.compile_options import merge_dials
from tilelang.testing.ir import collect_calls, collect_nodes

_TARGET = tvm.target.Target({"kind": "cuda", "arch": "sm_89"})


def _apply(func, config):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config=config):
        return tilelang.cuda.transform.ApplyScheduleConfig()(mod)["main"]


def _optimize_loops(func, **config):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config={f"tl.{name}": value for name, value in config.items()}):
        return tilelang.cuda.transform.OptimizeScheduleLoops()(mod)["main"]


def test_loop_interchange_preserves_element_coordinates():
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), T.float32), B: T.Tensor((4, 8), T.float32)):
        for i in T.serial(8):
            for j in T.serial(4):
                B[j, i] = A[j, i] + 1

    inner, outer = collect_nodes(_optimize_loops(kernel, loop_interchange=True), tvm.tirx.For)
    assert (int(outer.extent), int(inner.extent)) == (4, 8)
    (store,) = collect_nodes(inner, tvm.tirx.BufferStore)
    assert store.indices[0].same_as(outer.loop_var) and store.indices[1].same_as(inner.loop_var)
    assert [int(loop.extent) for loop in collect_nodes(kernel, tvm.tirx.For)] == [4, 8]


def test_hoist_only_unconditional_read_only_loads():
    @T.prim_func
    def kernel(A: T.Tensor((8,), T.float32), B: T.Tensor((8,), T.float32)):
        for i in T.serial(8):
            B[i] = A[0] * A[i] + A[0]
        for j in T.serial(8):
            B[j] = B[0] + 1
        for k in T.serial(8):
            if k > 0:
                B[k] = A[1]

    transformed = _optimize_loops(kernel, hoist_invariant_load=True)
    (binding,) = collect_nodes(transformed, tvm.tirx.Bind)
    assert binding.value.buffer.name == "A" and int(binding.value.indices[0]) == 0
    first, second, guarded = collect_nodes(transformed, tvm.tirx.For)
    (varying,) = collect_nodes(first, tvm.tirx.BufferLoad)
    assert varying.indices[0].same_as(first.loop_var)
    assert collect_nodes(second, tvm.tirx.BufferLoad)[0].buffer.name == "B"
    assert collect_nodes(guarded, tvm.tirx.BufferLoad)[0].buffer.name == "A"


def test_independent_and_pointwise_fusion_are_separate():
    @T.prim_func
    def kernel(A: T.Tensor((8,), T.float32), B: T.Tensor((8,), T.float32), C: T.Tensor((8,), T.float32)):
        for i in T.serial(8):
            B[i] = A[i] + 1
        for j in T.serial(8):
            C[j] = A[j] * 2
        for k in T.serial(8):
            C[k] = T.max(C[k], 0.0)

    for fusion, epilogue, counts in [(False, False, [1, 1, 1]), (True, False, [2, 1]), (False, True, [1, 2]), (True, True, [3])]:
        func = _optimize_loops(kernel, loop_fusion=fusion, epilogue_fusion=epilogue)
        loops = collect_nodes(func, tvm.tirx.For)
        assert [len(collect_nodes(loop, tvm.tirx.BufferStore)) for loop in loops] == counts
        for loop in loops:
            for store in collect_nodes(loop, tvm.tirx.BufferStore):
                assert store.indices[0].same_as(loop.loop_var)


def test_fusion_preserves_cross_iteration_dependency():
    @T.prim_func
    def kernel(A: T.Tensor((8,), T.float32), B: T.Tensor((8,), T.float32)):
        for i in T.serial(8):
            B[i] = A[i] + 1
        for j in T.serial(8):
            A[j] = B[7 - j]

    transformed = _optimize_loops(kernel, loop_fusion=True, epilogue_fusion=True)
    assert len(collect_nodes(transformed, tvm.tirx.For)) == 2


def test_loop_interchange_preserves_dependent_bounds_and_aliases():
    @T.prim_func
    def triangular(A: T.Tensor((8, 8), T.float32)):
        for i in T.serial(8):
            for j in T.serial(i + 1):
                A[j, i] = 1.0

    @T.prim_func
    def aliased(A: T.Tensor((8, 8), T.float32), B: T.Tensor((8, 8), T.float32)):
        for i in T.serial(8):
            for j in T.serial(8):
                B[j, i] = A[i, j]

    for func in (triangular, aliased.with_attr("tl.non_restrict_params", [buf.data for buf in aliased.buffer_map.values()])):
        transformed = _optimize_loops(func, loop_interchange=True)
        tvm.ir.assert_structural_equal(transformed.body, func.body)


def test_reuse_predicate_binds_repeated_mask():
    @T.prim_func
    def kernel(A: T.Tensor((32,), T.float32), B: T.Tensor((32,), T.float32), C: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            B[tx] = T.if_then_else(tx < 17, A[tx], 0.0)
            C[tx] = T.if_then_else(tx < 17, A[tx] + 1.0, -1.0)

    masks = []

    @tvm.ir.instrument.pass_instrument
    class CaptureMasks:
        def run_after_pass(self, mod, info):
            if info.name == "tirx.CommonSubexprElim":
                masks.extend(bind for bind in collect_nodes(mod, tvm.tirx.Bind) if bind.value.dtype == "bool")

    with tvm.transform.PassContext(config={"tl.reuse_predicate": True}, instruments=[CaptureMasks()]):
        tilelang.lower(kernel, target=_TARGET)
    assert any(isinstance(bind.value, tvm.tirx.LT) and int(bind.value.b) == 17 for bind in masks)


def test_reduction_fusion_preserves_initialization_and_update_order():
    @T.prim_func
    def kernel(A: T.Tensor((8,), T.float32), B: T.Tensor((2,), T.float32)):
        total = T.alloc_local((1,), T.float32)
        squares = T.alloc_local((1,), T.float32)
        total[0] = 0.0
        for i in T.serial(8):
            total[0] += A[i]
        squares[0] = 0.0
        for j in T.serial(8):
            squares[0] += A[j] * A[j]
        B[0] = total[0]
        B[1] = squares[0]

    transformed = _optimize_loops(kernel, reduction_fusion=True)
    (loop,) = collect_nodes(transformed, tvm.tirx.For)
    assert [s.buffer.name for s in collect_nodes(loop, tvm.tirx.BufferStore)] == ["total", "squares"]
    stores = collect_nodes(transformed, tvm.tirx.BufferStore)
    assert [s.buffer.name for s in stores[:4]] == ["total", "squares", "total", "squares"]
    assert len(collect_nodes(_optimize_loops(kernel, loop_fusion=True), tvm.tirx.For)) == 2


def test_fuse_lowered_local_reductions():
    @T.prim_func
    def kernel(A: T.Tensor((32, 4, 8), T.float32), B: T.Tensor((32, 4), T.float32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            values = T.alloc_local((4, 8), T.float32)
            sums = T.alloc_local((4,), T.float32)
            peaks = T.alloc_local((4,), T.float32)
            for i in T.serial(4):
                for j in T.serial(8):
                    values[i, j] = A[tx, i, j]
            T.reduce_sum(values, sums, dim=1)
            T.reduce_max(values, peaks, dim=1)
            for k in T.serial(4):
                B[tx, k] = sums[k] + peaks[k]

    updates = []

    @tvm.ir.instrument.pass_instrument
    class CaptureReductions:
        def run_after_pass(self, mod, info):
            if info.name == "tl.OptimizeScheduleLoops":
                for loop in collect_nodes(mod, tvm.tirx.For):
                    if int(loop.extent) == 8:
                        updates.append([store.buffer.name for store in collect_nodes(loop, tvm.tirx.BufferStore)])

    with tvm.transform.PassContext(config={"tl.reduction_fusion": True}, instruments=[CaptureReductions()]):
        tilelang.lower(kernel, target=_TARGET)
    assert ["sums", "peaks"] in updates


def _loop_kernel(num_stages=0):
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=32):
            for k in T.Pipelined(4, num_stages=num_stages, annotations={"pragma_unroll_explicit": True}):
                A[k] += 1
            for j in T.serial(4, annotations={"pragma_unroll_explicit": True}):
                A[j] += 1

    return kernel


@pytest.mark.parametrize("local_stages,override,expected", [(0, 3, 3), (2, 3, 3), (2, 0, None), (2, None, 2)])
def test_num_stages_override(local_stages, override, expected):
    func = _loop_kernel(local_stages)
    config = {} if override is None else {"tl.num_stages": override}
    transformed = _apply(func, config)
    loops = {str(loop.loop_var.name): loop for loop in collect_nodes(transformed, tvm.tirx.For)}
    value = loops["k"].annotations.get("num_stages")
    assert (None if value is None else int(value)) == expected
    assert "num_stages" not in loops["j"].annotations
    assert all("tl.pipelined" not in loop.annotations for loop in loops.values())
    # Applying an override must leave the reusable input function unchanged.
    original = {str(loop.loop_var.name): loop for loop in collect_nodes(func, tvm.tirx.For)}
    assert int(original["k"].annotations.get("num_stages", 0)) == local_stages


def test_manual_pipeline_is_preserved():
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=32):
            for k in T.Pipelined(4, order=[0], stage=[0]):
                A[k] += 1

    transformed = _apply(kernel, {"tl.num_stages": 3, "tl.pipeline_stage": [0, 1], "tl.pipeline_order": [1, 0]})
    (loop,) = [loop for loop in collect_nodes(transformed, tvm.tirx.For) if str(loop.loop_var.name) == "k"]
    assert "num_stages" not in loop.annotations
    assert "tl_pipeline_stage_override" not in loop.annotations
    assert "tl_pipeline_order_override" not in loop.annotations
    assert list(map(int, loop.annotations["tl_pipeline_order"])) == [0]
    assert list(map(int, loop.annotations["tl_pipeline_stage"])) == [0]


def _plan_pipeline(config, *, inject=False):
    @T.prim_func
    def kernel(A: T.Tensor((4, 128), T.float32), B: T.Tensor((4, 128), T.float32), C: T.Tensor((4, 128), T.float32)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((128,), T.float32)
            U = T.alloc_shared((128,), T.float32)
            for k in T.Pipelined(4, num_stages=3, annotations={"pragma_unroll_explicit": True}):
                T.copy(A[k, 0], S)
                T.copy(B[k, 0], U)
                for i in T.Parallel(128):
                    C[k, i] = S[i] + U[i]

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_90"})
    mod = tvm.IRModule.from_expr(kernel.with_attr("global_symbol", "main"))
    settings = {
        "tl.UnrollLoop": {"auto_max_extent": 4},
        **config,
    }
    with tvm.transform.PassContext(config=settings):
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.cuda.transform.ApplyScheduleConfig()(mod)
        mod = tilelang.cuda.transform.AutoWarpSpecialization()(mod)
        mod = tilelang.cuda.transform.MaterializeWSSchedule()(mod)
        mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
        mod = tilelang.transform.UnrollLoop()(mod)
        mod = tilelang.transform.PipelinePlanning()(mod)
        if inject:
            return tilelang.transform.InjectSoftwarePipeline()(mod)
    (loop,) = [loop for loop in collect_nodes(mod, tvm.tirx.For) if loop.loop_var.name == "k"]
    return loop


@pytest.mark.parametrize(
    "config,stages,order,depth",
    [
        ({"tl.pipeline_stage": [0, 0, 1]}, [0, 0, 1], [0, 1, 2], 2),
        ({"tl.pipeline_stage": [0, 1, 2]}, [0, 1, 2], [0, 1, 2], 3),
        ({"tl.pipeline_order": [1, 0, 2]}, [0, 0, 2], [1, 0, 2], 3),
        ({"tl.num_stages": 1, "tl.pipeline_order": [1, 0, 2]}, [0, 0, 1], [1, 0, 2], 2),
        ({"tl.pipeline_stage": [0, 0, 1], "tl.pipeline_order": [1, 0, 2]}, [0, 0, 1], [1, 0, 2], 2),
    ],
)
def test_pipeline_plan(config, stages, order, depth):
    annotations = _plan_pipeline(config).annotations
    assert list(map(int, annotations["software_pipeline_stage"])) == stages
    assert list(map(int, annotations["software_pipeline_order"])) == order
    assert int(annotations["tl_pipelined_num_stages"]) == depth
    if stages == [0, 1, 2]:
        assert list(map(int, annotations["software_pipeline_async_producers"])) == [1, 0, 0]
    assert "tl_pipeline_stage_override" not in annotations
    assert "tl_pipeline_order_override" not in annotations


@pytest.mark.parametrize("stages", [[0, 0, 1], [0, 1, 2]])
def test_injected_pipeline_uses_configured_stages(stages):
    mod = _plan_pipeline({"tl.pipeline_stage": stages, "tl.pipeline_order": [1, 0, 2]}, inject=True)
    (loop,) = [loop for loop in collect_nodes(mod, tvm.tirx.For) if "tl_pipelined_num_stages" in loop.annotations]
    assert int(loop.annotations["tl_pipelined_num_stages"]) == max(stages) + 1
    assert int(tvm.arith.Analyzer().simplify(loop.extent)) == 4 - max(stages)


@pytest.mark.parametrize("minimum,expected", [(1, 2), (3, 3)])
def test_buffer_versions_respects_liveness(minimum, expected):
    mod = _plan_pipeline({"tl.pipeline_stage": [0, 0, 1], "tl.buffer_versions": minimum}, inject=True)
    buffers = {load.buffer.name: load.buffer for load in collect_nodes(mod, tvm.tirx.BufferLoad)}
    for name in ("S", "U"):
        assert list(map(int, buffers[name].shape)) == [expected, 128]
    (loop,) = [loop for loop in collect_nodes(mod, tvm.tirx.For) if "tl_pipelined_num_stages" in loop.annotations]
    assert int(loop.annotations["tl_pipelined_num_stages"]) == 2


@pytest.mark.parametrize("config", [{"tl.num_stages": 0}, {"tl.pipeline_stage": [0, 0, 0]}])
def test_single_stage_order(config):
    loop = _plan_pipeline({**config, "tl.pipeline_order": [1, 0, 2]})
    assert "software_pipeline_stage" not in loop.annotations
    first, second, _ = loop.body.seq
    assert any(load.buffer.name == "B" for load in collect_nodes(first, tvm.tirx.BufferLoad))
    assert any(load.buffer.name == "A" for load in collect_nodes(second, tvm.tirx.BufferLoad))


def test_pipeline_override_rejects_wrong_length_and_dependencies():
    with pytest.raises(tvm.error.InternalError, match="expects 3 scheduled statements"):
        _plan_pipeline({"tl.pipeline_stage": [0, 1]})
    with pytest.raises(tvm.error.InternalError, match="reverses a buffer dependency"):
        _plan_pipeline({"tl.pipeline_stage": [0, 0, 0], "tl.pipeline_order": [2, 1, 0]})
    with pytest.raises(tvm.error.InternalError, match="exceeds the loop extent"):
        _plan_pipeline({"tl.pipeline_stage": [0, 0, 5]})


def test_pipeline_survives_early_unrolling():
    mod = tvm.IRModule.from_expr(_loop_kernel().with_attr("global_symbol", "main"))
    settings = {"tl.pipeline_stage": [0], "tl.UnrollLoop": {"auto_max_extent": 4}}
    with tvm.transform.PassContext(config=settings):
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        mod = tilelang.cuda.transform.ApplyScheduleConfig()(mod)
        mod = tilelang.transform.UnrollLoop()(mod)
    (loop,) = collect_nodes(mod, tvm.tirx.For)
    assert list(map(int, loop.annotations["tl_pipeline_stage_override"])) == [0]


def test_tile_grouping_reuses_attention_tiles():
    from examples.flash_attention.example_mha_fwd_bhsd import flashattn

    func = flashattn.jit_impl.get_tir(1, 1, 512, 512, 64, False)
    mod = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=True, default_threads=128)(tvm.IRModule.from_expr(func))

    def grid_size(module):
        return next(
            int(stmt.value)
            for stmt in collect_nodes(module, tvm.tirx.AttrStmt)
            if stmt.attr_key == "thread_extent" and stmt.node.thread_tag == "blockIdx.x"
        )

    with tvm.transform.PassContext(config=merge_dials({"schedule": {"tile_grouping": 2}})):
        grouped = tilelang.cuda.transform.TileGrouping()(mod)
    assert grid_size(mod) == 8
    assert grid_size(grouped) == 4


@pytest.mark.parametrize("manual", [False, True])
def test_tile_grouping_preserves_unmatched_kernel_swizzle(manual):
    @T.prim_func
    def kernel(A: T.Tensor((16, 16, 32), T.float32)):
        with T.Kernel(16, 16, threads=32) as (bx, by):
            T.use_swizzle(4, order="column", enable=manual)
            for i in T.Parallel(32):
                A[by, bx, i] += 1

    with tvm.transform.PassContext(config=merge_dials({"schedule": {"tile_grouping": 8}})):
        source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert source.count("tl::rasterization2D") == int(manual)
    if manual:
        assert "tl::rasterization2DColumn<4>()" in source


@pytest.mark.parametrize(
    "mode,aggressive,disabled", [(None, False, False), ("off", False, True), ("standard", False, False), ("aggressive", True, False)]
)
def test_buffer_reuse_controls_shared_allocation(monkeypatch, mode, aggressive, disabled):
    @T.prim_func
    def kernel(A: T.Tensor((2, 128), T.float32), B: T.Tensor((2, 128), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            U = T.alloc_shared((128,), T.float32)
            T.copy(A[0, 0], S)
            T.copy(S, B[0, 0])
            T.copy(A[1, 0], U)
            T.copy(U, B[1, 0])

    merge = tilelang.transform.MergeSharedMemoryAllocations
    calls = []

    def record_merge(**kwargs):
        calls.append(kwargs)
        return merge(**kwargs)

    monkeypatch.setattr(tilelang.transform, "MergeSharedMemoryAllocations", record_merge)
    with tvm.transform.PassContext(config=merge_dials({"schedule": {"buffer_reuse": mode}})):
        tilelang.lower(kernel, target=_TARGET)
    assert calls == [{"enable_aggressive_merge": aggressive, "disable_reuse": disabled}]


def _copy_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            F = T.alloc_fragment((128,), T.float32)
            T.copy(A, S, prefer_instruction="sync", coalesced_width=1)
            T.copy(S, F)
            T.copy(F, B)
            T.copy(S, B)
            T.async_copy(A, S)
            T.ptx_wait_group(0)
            barrier = T.alloc_barrier([32])
            T.tma_copy(A, S, barrier=barrier, eviction_policy="evict_last")

    return kernel


@pytest.mark.parametrize("instruction,expected_indices", [("sync", [0, 3]), ("cp_async", [0]), ("tma", [0, 3])])
def test_copy_schedule_override(instruction, expected_indices):
    func = _apply(
        _copy_kernel(),
        {
            "tl.coalesced_width": 2,
            "tl.prefer_instruction": instruction,
        },
    )
    calls = collect_calls(func, op="tl.tileop.copy")
    assert len(calls) == 4
    for index, call in enumerate(calls):
        assert int(call.annotations["coalesced_width"]) == 2
        assert "eviction_policy" not in call.annotations
        assert "disable_tma" not in call.annotations
        if index in expected_indices:
            assert call.annotations["prefer_instruction"].value == instruction
        else:
            assert "prefer_instruction" not in call.annotations
    (explicit_async,) = collect_calls(func, op="tl.tileop.async_copy")
    assert "prefer_instruction" not in explicit_async.annotations
    assert "disable_tma" not in explicit_async.annotations
    (explicit_tma,) = collect_calls(func, op="tl.tileop.tma_copy")
    assert int(explicit_tma.annotations["eviction_policy"]) == 2
    assert "prefer_instruction" not in explicit_tma.annotations
    assert "disable_tma" not in explicit_tma.annotations


def test_per_buffer_cache_policy_preserves_explicit_hints():
    transformed = _apply(_copy_kernel(), {"tl.per_buffer_cache_policy": {"A": "evict_first", "B": "evict_last"}})
    load, local_read, local_write, store = collect_calls(transformed, op="tl.tileop.copy")
    assert int(load.annotations["eviction_policy"]) == 1
    assert int(store.annotations["eviction_policy"]) == 2
    assert "eviction_policy" not in local_read.annotations
    assert "eviction_policy" not in local_write.annotations
    (explicit_async,) = collect_calls(transformed, op="tl.tileop.async_copy")
    assert "eviction_policy" not in explicit_async.annotations
    (explicit_tma,) = collect_calls(transformed, op="tl.tileop.tma_copy")
    assert int(explicit_tma.annotations["eviction_policy"]) == 2


def test_parallel_coalesced_width():
    @T.prim_func
    def kernel(A: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=32):
            for i, j in T.Parallel(32, 32, coalesced_width=1):
                A[i, j] += 1

    func = _apply(kernel, {"tl.coalesced_width": 4})
    loops = {str(loop.loop_var.name): loop for loop in collect_nodes(func, tvm.tirx.For)}
    assert int(loops["i"].annotations["coalesced_width"]) == 4
    assert "coalesced_width" not in loops["j"].annotations


def test_gemm_warp_policy():
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), T.float16), B: T.Tensor((64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            U = T.alloc_shared((64, 64), T.float16)
            C = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, S)
            T.copy(B, U)
            T.gemm(S, U, C, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)

    transformed = _apply(kernel, {"tl.gemm_warp_policy": 2})
    (call,) = collect_calls(transformed, op="tl.tileop.gemm")
    assert int(call.args[8]) == 2
    (original,) = collect_calls(kernel, op="tl.tileop.gemm")
    assert int(original.args[8]) == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("tl.num_stages", -1),
        ("tl.coalesced_width", 0),
        ("tl.gemm_warp_policy", 3),
        ("tl.prefer_instruction", "invalid"),
    ],
)
def test_invalid_schedule_config(key, value):
    with pytest.raises(tvm.error.InternalError, match=key):
        _apply(_loop_kernel(), {key: value})


def test_schedule_dials_change_public_lowering():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            T.copy(A, S)
            T.copy(S, B)

    with tvm.transform.PassContext(config=merge_dials({"schedule": {"prefer_instruction": "sync"}})):
        sync_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    with tvm.transform.PassContext(config=merge_dials({"schedule": {"prefer_instruction": "cp_async"}})):
        async_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert "cp_async_gs" not in sync_source
    assert "cp_async_gs" in async_source
    with tvm.transform.PassContext(config={"tl.prefer_instruction": "sync"}):
        explicit_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert explicit_source == sync_source


@pytest.mark.parametrize("disable_tma", [False, True])
def test_per_copy_tma_hints_survive_schedule_config(disable_tma):
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), T.float16), B: T.Tensor((64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            T.copy(A, S)
            T.copy(S, B, disable_tma=disable_tma, eviction_policy="evict_last")

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_90"})
    config = {"tl.prefer_instruction": "cp_async", "tl.per_buffer_cache_policy": {"B": "evict_first"}}
    with tvm.transform.PassContext(config=config):
        source = tilelang.lower(kernel, target=target).kernel_source
    if disable_tma:
        assert "tl::tma_store" not in source
    else:
        assert "tl::tma_store<tl::CacheHintSm90::EVICT_LAST>" in source


def test_sync_dial_preserves_explicit_async_codegen():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            U = T.alloc_shared((128,), T.float32)
            T.copy(A, S)
            T.async_copy(A, U)
            T.ptx_wait_group(0)
            for i in T.Parallel(128):
                B[i] = S[i] + U[i]

    with tvm.transform.PassContext(config=merge_dials({"schedule": {"prefer_instruction": "sync"}})):
        source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert source.count("tl::cp_async_gs<") == 1
    assert "cp_async_wait<0>" in source
