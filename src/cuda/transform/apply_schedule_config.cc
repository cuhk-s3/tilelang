/*!
 * \file apply_schedule_config.cc
 * \brief Apply CUDA scheduling overrides before scheduling and layout
 * inference.
 */

#include <tvm/ir/transform.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <limits>
#include <utility>

#include "cuda/op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/check.h"
#include "transform/common/attr.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Optional<Integer> ReadIntegerConfig(const tvm::transform::PassContext &ctx,
                                    const char *key, int64_t min_value,
                                    int64_t max_value) {
  Optional<Integer> value = ctx->GetConfig<Integer>(key);
  if (value.defined()) {
    int64_t number = value.value()->value;
    ICHECK(number >= min_value && number <= max_value)
        << key << " must be in [" << min_value << ", " << max_value << "], got "
        << number;
  }
  return value;
}

class ScheduleConfigApplier : public StmtExprMutator {
public:
  explicit ScheduleConfigApplier(const tvm::transform::PassContext &ctx)
      : num_stages_(ReadIntegerConfig(ctx, kScheduleNumStages, 0,
                                      std::numeric_limits<int>::max())),
        coalesced_width_(ReadIntegerConfig(ctx, kScheduleCoalescedWidth, 1,
                                           std::numeric_limits<int>::max())),
        gemm_warp_policy_(
            ReadIntegerConfig(ctx, kScheduleGemmWarpPolicy, 0, 2)),
        prefer_instruction_(ctx->GetConfig<String>(kSchedulePreferInstruction)),
        stages_(ctx->GetConfig<Array<Integer>>(kSchedulePipelineStage)),
        orders_(ctx->GetConfig<Array<Integer>>(kSchedulePipelineOrder)) {
    if (auto policies =
            ctx->GetConfig<Map<String, String>>(kSchedulePerBufferCachePolicy)) {
      for (const auto &[name, policy] : policies.value()) {
        ICHECK(!name.empty() && (policy == "evict_normal" ||
                                 policy == "evict_first" ||
                                 policy == "evict_last"))
            << kSchedulePerBufferCachePolicy << " expects a buffer name and "
            << "evict_normal, evict_first or evict_last, got " << name << "="
            << policy;
        cache_policies_.Set(name, Integer(policy == "evict_first" ? 1
                                         : policy == "evict_last" ? 2
                                                                  : 0));
      }
    }
    if (prefer_instruction_.has_value()) {
      const String &instruction = prefer_instruction_.value();
      ICHECK(instruction == "sync" || instruction == "cp_async" ||
             instruction == "tma")
          << kSchedulePreferInstruction
          << " must be sync, cp_async, or tma, got " << instruction;
    }
    if (stages_.defined()) {
      ICHECK(!stages_.value().empty()) << kSchedulePipelineStage;
      int64_t max_stage = 0;
      for (const Integer &stage : stages_.value()) {
        ICHECK(!stage->dtype.is_bool() && stage->value >= 0 &&
               stage->value < std::numeric_limits<int>::max())
            << kSchedulePipelineStage << " requires nonnegative stage numbers";
        max_stage = std::max(max_stage, stage->value);
      }
      num_stages_ = Integer(static_cast<int>(max_stage + 1));
    }
    if (orders_.defined()) {
      const Array<Integer> &orders = orders_.value();
      ICHECK(!orders.empty()) << kSchedulePipelineOrder;
      ICHECK(!stages_.defined() || orders.size() == stages_.value().size())
          << "tl.pipeline_stage and tl.pipeline_order must have equal length";
    }
  }

  PrimFunc Rewrite(PrimFunc func) {
    Stmt body = VisitStmt(func->body);
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    bool saved_manual_ws = manual_ws_;
    if (op->attr_key == "warp_specialize" ||
        op->attr_key == attr::kWarpSpecializationScope) {
      manual_ws_ = true;
    }
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    manual_ws_ = saved_manual_ws;
    return stmt;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    bool saved_manual_ws = manual_ws_;
    manual_ws_ = manual_ws_ || op->annotations.count(kWSScheduleKey);
    Stmt block = StmtExprMutator::VisitStmt_(op);
    manual_ws_ = saved_manual_ws;
    return block;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    bool outermost_parallel =
        op->kind == ForKind::kParallel && parallel_depth_ == 0;
    if (op->kind == ForKind::kParallel) {
      ++parallel_depth_;
    }
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    if (op->kind == ForKind::kParallel) {
      --parallel_depth_;
    }
    Map<String, Any> annotations = loop->annotations;
    bool pipelined =
        annotations.count(attr::kPipelined) || annotations.count("num_stages");
    annotations.erase(attr::kPipelined);
    if (pipelined && !HasExplicitPipelineSchedule(loop.get()) &&
        !(manual_ws_ && (stages_.defined() || orders_.defined()))) {
      if (num_stages_.defined()) {
        if (num_stages_.value()->value == 0) {
          annotations.erase("num_stages");
        } else {
          annotations.Set("num_stages", num_stages_.value());
        }
      }
      if (stages_.defined()) {
        annotations.Set(attr::kPipelineStageOverride, stages_.value());
      }
      if (orders_.defined()) {
        if (!annotations.count("num_stages")) {
          // With pipelining disabled, only reorder within each iteration.
          annotations.Set("num_stages", Integer(1));
          annotations.Set(attr::kPipelineStageOverride,
                          Array<Integer>(orders_.value().size(), Integer(0)));
        }
        annotations.Set(attr::kPipelineOrderOverride, orders_.value());
      }
    }
    if (outermost_parallel && coalesced_width_.defined()) {
      annotations.Set("coalesced_width", coalesced_width_.value());
    }
    loop.CopyOnWrite()->annotations = std::move(annotations);
    return loop;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    static const Op &async_copy_op = Op::Get("tl.tileop.async_copy");
    static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
    if (call->op.same_as(copy_op) || call->op.same_as(async_copy_op) ||
        call->op.same_as(tma_copy_op)) {
      return RewriteCopy_(call, call->op.same_as(copy_op));
    }
    if (!gemm_warp_policy_.defined()) {
      return call;
    }
    const auto *callee = call->op.as<OpNode>();
    if (callee == nullptr) {
      return call;
    }
    const String &name = callee->name;
    int policy_index = -1;
    if (name == "tl.tileop.gemm" || name == "tl.tileop.wgmma_gemm" ||
        name == "tl.tileop.tcgen05_gemm" ||
        name == "tl.tileop.gemm_blockscaled" ||
        name == "tl.tileop.tcgen05_gemm_blockscaled") {
      policy_index = 8;
    } else if (name == "tl.tileop.gemm_sp" ||
               name == "tl.tileop.wgmma_gemm_sp" ||
               name == "tl.tileop.tcgen05_gemm_sp") {
      policy_index = 10;
    }
    if (policy_index >= 0) {
      ICHECK_GT(call->args.size(), policy_index) << name;
      call.CopyOnWrite()->args.Set(policy_index, gemm_warp_policy_.value());
    }
    return call;
  }

  Call RewriteCopy_(Call call, bool ordinary_copy) const {
    Map<String, ObjectRef> annotations = call->annotations;
    if (coalesced_width_.defined()) {
      annotations.Set("coalesced_width", coalesced_width_.value());
    }
    // Explicit async APIs own their synchronization and instruction family.
    bool set_policy = !cache_policies_.empty() &&
                      !annotations.count("eviction_policy") &&
                      !call->op.same_as(Op::Get("tl.tileop.async_copy"));
    if ((ordinary_copy && prefer_instruction_.has_value()) || set_policy) {
      TileOperator tile_op = ParseOperator(call);
      const auto *copy = tile_op.as<CopyNode>();
      ICHECK(copy != nullptr);
      bool global_to_shared =
          IsGlobalBuffer(copy->src) && IsSharedBuffer(copy->dst);
      bool shared_to_global =
          IsSharedBuffer(copy->src) && IsGlobalBuffer(copy->dst);
      if (ordinary_copy && prefer_instruction_.has_value()) {
        const String &instruction = prefer_instruction_.value();
        if (global_to_shared || (shared_to_global && instruction != "cp_async")) {
          annotations.Set("prefer_instruction", StringImm(instruction));
        }
      }
      if (set_policy && (global_to_shared || shared_to_global)) {
        const Buffer &global = global_to_shared ? copy->src : copy->dst;
        if (auto policy = cache_policies_.Get(global->name)) {
          annotations.Set("eviction_policy", policy.value());
        }
      }
    }
    call.CopyOnWrite()->annotations = std::move(annotations);
    return call;
  }

  Optional<Integer> num_stages_;
  Optional<Integer> coalesced_width_;
  Optional<Integer> gemm_warp_policy_;
  Optional<String> prefer_instruction_;
  Optional<Array<Integer>> stages_;
  Optional<Array<Integer>> orders_;
  Map<String, Integer> cache_policies_;
  bool manual_ws_ = false;
  int parallel_depth_ = 0;
};

} // namespace

tvm::transform::Pass ApplyScheduleConfig() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      tvm::transform::PassContext ctx) -> PrimFunc {
    return ScheduleConfigApplier(ctx).Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.ApplyScheduleConfig", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.cuda.transform.ApplyScheduleConfig",
                              ApplyScheduleConfig);
}

} // namespace tl
} // namespace tvm
