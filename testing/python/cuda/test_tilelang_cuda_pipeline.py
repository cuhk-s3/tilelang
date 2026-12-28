"""Trace real CUDA lowering without compiling or launching a device binary."""

import tilelang
from tilelang import tvm
from tilelang.cuda.compile_options import merge_dials
from tilelang.cuda.pipeline import CUDAPassPipelineBody


def test_gemm_pipeline_edits_and_default_round_trip():
    from examples.gemm.example_gemm import matmul

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    func = matmul.get_tir(M=256, N=256, K=256, block_M=128, block_N=128, block_K=32)

    @tvm.ir.instrument.pass_instrument
    class Trace:
        def __init__(self):
            self.names = []

        def run_before_pass(self, mod, info):
            self.names.append(info.name)

    def lower(**dials):
        trace = Trace()
        config = merge_dials(dials, {"tl.disable_data_race_check": True})
        with target, tvm.transform.PassContext(opt_level=3, config=config, instruments=[trace]):
            CUDAPassPipelineBody(tvm.IRModule.from_expr(func), target)
        return trace.names

    defaults = tilelang.get_default_pipeline()
    original = lower()
    assert lower(pipeline=defaults) == original
    assert "tl.AutoWarpSpecialization" not in original
    assert "tl.VerifyParallelLoop" not in original
    assert "tirx.CommonSubexprElim" not in original

    stage = defaults["optimization"]
    edited = stage.replace("TirSimplify,RemoveNoOp,HoistIfThenElse", "RemoveNoOp,Simplify,Simplify,HoistIfThenElse")
    expected = original.copy()
    index = expected.index("s_tir.RenormalizeSplitPattern") + 1
    assert expected[index : index + 2] == ["tirx.Simplify", "tirx.RemoveNoOp"]
    expected[index : index + 2] = ["tirx.RemoveNoOp", "tl.Simplify", "tl.Simplify"]
    assert lower(pipeline={"optimization": edited}) == expected

    defaults["optimization"] = edited
    assert tilelang.get_default_pipeline()["optimization"] == stage
    assert lower(pipeline=defaults, schedule={"reuse_predicate": True}).count("tirx.CommonSubexprElim") == 1
