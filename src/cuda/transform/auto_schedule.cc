/*!
 * \file auto_schedule.cc
 * \brief Derive role-based warp-specialization schedules for eligible kernels.
 *
 * For each eligible kernel — a tilelang_root block with a known
 * threadIdx.x extent, no existing schedule, and no manual warp specialization —
 * the entrypoint gives every schedulable statement a stable "tl.ws_op_id"
 * marker and checks the schedulability contract (preprocess_ir), then asks the
 * scheduler for a typed WSSchedule, which MaterializeWSSchedule then
 * lowers. The kernel body itself only gains the id markers; any kernel
 * preprocessing or the scheduler declines is left byte-for-byte
 * unchanged.
 *
 * TODO: verify dependence coverage of USER-PROVIDED schedules with a real
 * dependence analysis (synthesized schedules cover exactly the cross-role
 * accesses they create; MaterializeWSSchedule does not verify dependence
 * coverage).
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "./auto_schedule/preprocess_ir.h"
#include "./auto_schedule/role_based_scheduler.h"
#include "./ws_analysis.h"
#include "cuda/op/builtin.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;
using namespace cuda;

namespace {

class AutoWarpSpecializationRewriter : public StmtMutator {
public:
  explicit AutoWarpSpecializationRewriter(Target target)
      : target_(std::move(target)) {}

private:
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    // Role ranges are expressed relative to the kernel's original worker
    // count, so carry the enclosing thread extent while visiting its root.
    if (op->attr_key == tirx::attr::thread_extent) {
      const auto *iv = op->node.as<IterVarNode>();
      if (iv && iv->thread_tag == "threadIdx.x") {
        int old_threads = original_threads_;
        original_threads_ = 0;
        if (const auto *value = op->value.as<IntImmNode>())
          original_threads_ = static_cast<int>(value->value);
        Stmt result = StmtMutator::VisitStmt_(op);
        original_threads_ = old_threads;
        return result;
      }
    }
    return StmtMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    // Existing schedules and manually specialized scopes are explicit
    // user decisions and take precedence over automatic planning.
    if (op->name_hint != "tilelang_root" || original_threads_ == 0 ||
        op->annotations.count(kWSScheduleKey) ||
        HasExplicitSchedule(op->body)) {
      return StmtMutator::VisitStmt_(op);
    }

    ffi::Optional<Stmt> body = PreprocessIR(op->body, target_);
    if (!body.defined())
      return GetRef<Stmt>(op);
    ffi::Optional<WSSchedule> schedule = RoleBasedSchedule(
        GetRef<SBlock>(op), body.value(), original_threads_, target_);
    if (!schedule.defined())
      return GetRef<Stmt>(op);

    auto annotations = op->annotations;
    annotations.Set(kWSScheduleKey, schedule.value());
    return SBlock(op->iter_vars, op->reads, op->writes, op->name_hint,
                  std::move(body).value(), op->init, op->alloc_buffers,
                  op->match_buffers, annotations, op->span);
  }

  Target target_;
  int original_threads_{0};
};

PrimFunc AutoWarpSpecializationImpl(PrimFunc func) {
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target.defined())
      << "AutoWarpSpecialization: PrimFunc has no bound target "
         "(BindTarget must run before AutoWarpSpecialization)";

  AutoWarpSpecializationRewriter rewriter(target.value());
  Stmt body = rewriter(func->body);
  if (body.same_as(func->body))
    return func;
  func.CopyOnWrite()->body = std::move(body);
  return func;
}

} // namespace

tvm::transform::Pass AutoWarpSpecialization() {
  auto pass_func = [](PrimFunc func, const IRModule &, const PassContext &) {
    return AutoWarpSpecializationImpl(std::move(func));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AutoWarpSpecialization", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.AutoWarpSpecialization",
                        AutoWarpSpecialization);
}

} // namespace tl
} // namespace tvm
