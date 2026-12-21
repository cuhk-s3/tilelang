/*!
 * \file optimize_schedule_loops.cc
 * \brief Optional CUDA loop rewrites on scalar TIR before buffer flattening.
 */

#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "op/utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// Kernel parameters normally have distinct storage. A pointer bound in the
// body, a buffer view or an explicit alias can invalidate that assumption.
bool CanReorderAccesses(const PrimFunc &func) {
  if (func->GetAttr<Array<Var>>(attr::kNonRestrictParams).defined() ||
      !func->GetAttr<Bool>(tirx::attr::kNoAlias, Bool(true)).value()) {
    return false;
  }
  bool safe = true;
  PreOrderVisit(func->body, [&](const ObjectRef &node) {
    if (!safe || !node.as<StmtNode>()) {
      return false;
    }
    if (const auto *alloc = node.as<AllocBufferNode>()) {
      safe = !alloc->annotations.count(tirx::attr::kVolatile);
    } else if (const auto *scope = node.as<AttrStmtNode>()) {
      safe = scope->attr_key != attr::volatile_scope;
    } else if (const auto *bind = node.as<BindNode>()) {
      safe = !bind->var.dtype().is_handle();
    } else if (const auto *block = node.as<SBlockNode>()) {
      safe = block->match_buffers.empty() &&
             !block->annotations.count(attr::kNonRestrictParams);
    }
    return safe;
  });
  return safe;
}

bool Uses(const PrimExpr &expr, const Var &var) {
  return UsesVar(expr,
                 [&](const VarNode *v) { return var.same_as(GetRef<Var>(v)); });
}

bool IsPlainLoop(const For &loop) {
  return (loop->kind == ForKind::kSerial || loop->kind == ForKind::kUnrolled) &&
         loop->annotations.empty() && !loop->thread_binding.defined() &&
         loop->HasTrivialStep() &&
         SideEffect(loop->min) == CallEffectKind::kPure &&
         SideEffect(loop->extent) == CallEffectKind::kPure;
}

bool SameIterationSpace(const For &left, const For &right) {
  return IsPlainLoop(left) && IsPlainLoop(right) && left->kind == right->kind &&
         left->loop_var.dtype() == right->loop_var.dtype() &&
         ExprDeepEqual()(left->min, right->min) &&
         ExprDeepEqual()(left->extent, right->extent);
}

bool HasAxis(const Array<PrimExpr> &indices, const Var &axis) {
  return std::any_of(
      indices.begin(), indices.end(),
      [&](const PrimExpr &index) { return index.same_as(axis); });
}

template <typename A, typename B> bool SameElement(const A &a, const B &b) {
  return a->buffer.same_as(b->buffer) &&
         std::equal(a->indices.begin(), a->indices.end(), b->indices.begin(),
                    b->indices.end(), ExprDeepEqual());
}

// Restrict reordering to straight-line scalar stores. Calls may hide pointer
// accesses or synchronization. Guards and short-circuit expressions may make
// a load conditional even when its indices are loop invariant.
class Accesses : public StmtExprVisitor {
public:
  std::vector<BufferStore> stores;
  std::vector<BufferLoad> loads;

  bool Collect(const Stmt &body) {
    VisitStmt(body);
    return safe_ && !stores.empty();
  }

  bool Writes(const Buffer &buffer) const {
    return std::any_of(stores.begin(), stores.end(),
                       [&](const BufferStore &store) {
                         return store->buffer->data.same_as(buffer->data);
                       });
  }

  bool IsReduction(const Var &axis) const {
    for (const BufferStore &store : stores) {
      if (!IsLocalBuffer(store->buffer, true) ||
          std::any_of(
              store->indices.begin(), store->indices.end(),
              [&](const PrimExpr &index) { return Uses(index, axis); }) ||
          !std::any_of(loads.begin(), loads.end(), [&](const BufferLoad &load) {
            return SameElement(store, load);
          })) {
        return false;
      }
    }
    return true;
  }

  // All uses of each written storage must denote the same element in an
  // iteration. A direct axis in a compact buffer makes iterations disjoint.
  bool IsPointwise(const Var &axis) const {
    for (const BufferStore &store : stores) {
      if (!HasAxis(store->indices, axis) ||
          store->buffer->buffer_type != BufferType::kDefault ||
          !store->buffer->axis_separators.empty()) {
        return false;
      }
      auto conflicts = [&](const auto &access) {
        return store->buffer->data.same_as(access->buffer->data) &&
               !SameElement(store, access);
      };
      if (std::any_of(stores.begin(), stores.end(), conflicts) ||
          std::any_of(loads.begin(), loads.end(), conflicts)) {
        return false;
      }
    }
    return true;
  }

  bool ReadsFrom(const Accesses &other) const {
    return std::any_of(loads.begin(), loads.end(), [&](const BufferLoad &load) {
      return other.Writes(load->buffer);
    });
  }

  bool IndependentOf(const Accesses &other) const {
    return !ReadsFrom(other) && !other.ReadsFrom(*this) &&
           std::none_of(
               stores.begin(), stores.end(),
               [&](const BufferStore &s) { return other.Writes(s->buffer); });
  }

private:
  void VisitStmt(const Stmt &stmt) final {
    if (!stmt.as<BufferStoreNode>() && !stmt.as<SeqStmtNode>()) {
      safe_ = false;
      return;
    }
    StmtExprVisitor::VisitStmt(stmt);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (op->predicate.defined() || !op->value.dtype().is_scalar() ||
        !(IsLocalBuffer(op->buffer, true) || IsGlobalBuffer(op->buffer))) {
      safe_ = false;
      return;
    }
    stores.push_back(GetRef<BufferStore>(op));
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (op->predicate.defined() || !op->dtype.is_scalar() ||
        !(IsGlobalBuffer(op->buffer) || IsSharedBuffer(op->buffer) ||
          IsLocalBuffer(op->buffer, true))) {
      safe_ = false;
      return;
    }
    loads.push_back(GetRef<BufferLoad>(op));
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *) final { safe_ = false; }
  void VisitExpr_(const ProducerLoadNode *) final { safe_ = false; }
  void VisitExpr_(const LetNode *) final { safe_ = false; }
  void VisitExpr_(const SelectNode *) final { safe_ = false; }
  void VisitExpr_(const AndNode *) final { safe_ = false; }
  void VisitExpr_(const OrNode *) final { safe_ = false; }

  bool safe_{true};
};

// LowerLocal emits one loop over output rows, each with an initializer
// followed by a serial or unrolled reduction. Check independence including
// the initializers before interleaving the rows of two such reductions.
struct ReductionRow {
  Array<Stmt> initializers;
  For update;
  Accesses accesses;

  bool Match(const Stmt &body) {
    const auto *seq = body.as<SeqStmtNode>();
    if (!seq || seq->seq.size() < 2 || !seq->seq.back().as<ForNode>()) {
      return false;
    }
    update = Downcast<For>(seq->seq.back());
    if (!accesses.Collect(update->body) ||
        !accesses.IsReduction(update->loop_var)) {
      return false;
    }
    for (size_t i = 0; i + 1 < seq->seq.size(); ++i) {
      Stmt init = seq->seq[i];
      const auto *store = init.as<BufferStoreNode>();
      if (!store || !accesses.Writes(store->buffer) ||
          !accesses.Collect(init)) {
        return false;
      }
      initializers.push_back(init);
    }
    return true;
  }
};

class LoopScheduler : public StmtMutator {
public:
  explicit LoopScheduler(const tvm::transform::PassContext &ctx)
      : interchange_(ctx->GetConfig<Bool>(kScheduleLoopInterchange, Bool(false))
                         .value()),
        fusion_(ctx->GetConfig<Bool>(kScheduleLoopFusion, Bool(false)).value()),
        epilogue_(
            ctx->GetConfig<Bool>(kScheduleEpilogueFusion, Bool(false)).value()),
        reduction_(ctx->GetConfig<Bool>(kScheduleReductionFusion, Bool(false))
                       .value()) {}

  bool Enabled() const {
    return interchange_ || fusion_ || epilogue_ || reduction_;
  }

private:
  Stmt VisitStmt_(const ForNode *op) final {
    For outer = Downcast<For>(StmtMutator::VisitStmt_(op));
    if (!interchange_ || !IsPlainLoop(outer) || !outer->body.as<ForNode>()) {
      return outer;
    }
    For inner = Downcast<For>(outer->body);
    const int64_t *extent = as_const_int(outer->extent);
    if (!extent || *extent <= 1 || !IsPlainLoop(inner) ||
        Uses(inner->min, outer->loop_var) ||
        Uses(inner->extent, outer->loop_var)) {
      return outer;
    }
    Accesses access;
    if (!access.Collect(inner->body) || !access.IsPointwise(outer->loop_var) ||
        !access.IsPointwise(inner->loop_var)) {
      return outer;
    }
    for (const BufferStore &store : access.stores) {
      if (!store->indices.back().same_as(outer->loop_var)) {
        return outer;
      }
    }
    outer.CopyOnWrite()->body = inner->body;
    inner.CopyOnWrite()->body = std::move(outer);
    return inner;
  }

  // An optional init between two reductions can move before the first
  // loop only when it is independent of that entire loop.
  For TryFuse_(const For &left, const For &right, const Stmt &init) const {
    if (!SameIterationSpace(left, right)) {
      return {};
    }
    const Var &axis = left->loop_var;
    Stmt rhs =
        Substitute(right->body, Map<Var, PrimExpr>{{right->loop_var, axis}});
    if (reduction_ && !init.defined() && left->body.as<SeqStmtNode>() &&
        rhs.as<SeqStmtNode>()) {
      ReductionRow x, y;
      if (x.Match(left->body) && y.Match(rhs) &&
          SameIterationSpace(x.update, y.update) &&
          x.accesses.IndependentOf(y.accesses)) {
        Stmt update = Substitute(
            y.update->body,
            Map<Var, PrimExpr>{{y.update->loop_var, x.update->loop_var}});
        Stmt updates = SeqStmt::Flatten(x.update->body, update);
        x.update.CopyOnWrite()->body = std::move(updates);
        For fused = left;
        fused.CopyOnWrite()->body =
            SeqStmt::Flatten(x.initializers, y.initializers, x.update);
        return fused;
      }
    }
    Accesses a, b;
    if (!a.Collect(left->body) || !b.Collect(rhs)) {
      return {};
    }
    Stmt body = SeqStmt::Flatten(left->body, rhs);
    bool reduce_a = a.IsReduction(axis), reduce_b = b.IsReduction(axis);
    if (reduce_a || reduce_b) {
      if (!reduction_ || !reduce_a || !reduce_b || !a.IndependentOf(b)) {
        return {};
      }
      if (init.defined()) {
        Accesses initializer;
        if (!initializer.Collect(init) || !initializer.IndependentOf(a) ||
            !SameElement(initializer.stores.front(), b.stores.front())) {
          return {};
        }
      }
    } else if (init.defined()) {
      return {};
    } else if (a.IndependentOf(b)) {
      if (!fusion_) {
        return {};
      }
    } else {
      Accesses combined;
      if (!epilogue_ || !b.ReadsFrom(a) || !combined.Collect(body) ||
          !combined.IsPointwise(axis)) {
        return {};
      }
    }
    For fused = left;
    fused.CopyOnWrite()->body = std::move(body);
    return fused;
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    if (!fusion_ && !epilogue_ && !reduction_) {
      return StmtMutator::VisitStmt_(op);
    }
    Array<Stmt> result;
    for (const Stmt &stmt : op->seq) {
      Stmt current = VisitStmt(stmt);
      if (current.as<ForNode>() && !result.empty()) {
        size_t pos = result.size() - 1;
        Stmt init;
        if (reduction_ && pos > 0 && result[pos].as<BufferStoreNode>()) {
          init = result[pos--];
        }
        if (result[pos].as<ForNode>()) {
          For fused = TryFuse_(Downcast<For>(result[pos]),
                               Downcast<For>(current), init);
          if (fused.defined()) {
            if (init.defined()) {
              result.Set(pos, init);
            }
            result.Set(result.size() - 1, fused);
            continue;
          }
        }
      }
      result.push_back(current);
    }
    return result.size() == 1 ? result[0] : SeqStmt(result, op->span);
  }

  bool interchange_, fusion_, epilogue_, reduction_;
};

class InvariantLoadHoister : public StmtMutator {
  class Replacer : public StmtExprMutator {
  public:
    Replacer(const Accesses &access, const Var &axis)
        : access_(access), axis_(axis) {}
    Array<Stmt> bindings;

  private:
    PrimExpr VisitExpr_(const BufferLoadNode *op) final {
      BufferLoad load = GetRef<BufferLoad>(op);
      if (access_.Writes(op->buffer) || Uses(load, axis_) ||
          std::any_of(op->indices.begin(), op->indices.end(),
                      [](const PrimExpr &i) {
                        return SideEffect(i) != CallEffectKind::kPure;
                      })) {
        return StmtExprMutator::VisitExpr_(op);
      }
      for (const Stmt &binding : bindings) {
        const auto *bind = binding.as<BindNode>();
        if (SameElement(Downcast<BufferLoad>(bind->value), load)) {
          return bind->var;
        }
      }
      Var value("invariant", load.dtype());
      bindings.push_back(Bind(value, load, op->span));
      return value;
    }

    const Accesses &access_;
    Var axis_;
  };

  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(StmtMutator::VisitStmt_(op));
    const int64_t *extent = as_const_int(loop->extent);
    Accesses access;
    if (!extent || *extent <= 1 || !IsPlainLoop(loop) ||
        !access.Collect(loop->body)) {
      return loop;
    }
    Replacer replacer(access, loop->loop_var);
    Stmt body = replacer(loop->body);
    if (replacer.bindings.empty()) {
      return loop;
    }
    loop.CopyOnWrite()->body = std::move(body);
    return SeqStmt::Flatten(replacer.bindings, loop);
  }
};

} // namespace

tvm::transform::Pass OptimizeScheduleLoops() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      tvm::transform::PassContext ctx) -> PrimFunc {
    if (!CanReorderAccesses(func)) {
      return func;
    }
    LoopScheduler scheduler(ctx);
    Stmt body = func->body;
    if (scheduler.Enabled()) {
      body = scheduler(std::move(body));
    }
    if (ctx->GetConfig<Bool>(kScheduleHoistInvariantLoad, Bool(false))
            .value()) {
      body = InvariantLoadHoister()(std::move(body));
    }
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.OptimizeScheduleLoops", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.cuda.transform.OptimizeScheduleLoops",
                              OptimizeScheduleLoops);
}

} // namespace tl
} // namespace tvm
