/*!
 * \file tile_grouping.cc
 * \brief Fuse adjacent forward-attention query tiles around a single K/V loop.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "op/copy.h"
#include "op/fill.h"
#include "op/gemm.h"
#include "op/reduce.h"
#include "op/utils.h"
#include "support/check.h"
#include "tir/transforms/ir_utils.h"
#include "transform/common/attr.h"
#include "transform/common/bind_utils.h"
#include "ws_analysis.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

template <typename T> bool Uses(const T &expr, const Var &var) {
  return UsesVar(expr,
                 [&](const VarNode *v) { return var.same_as(GetRef<Var>(v)); });
}

// Require a direct tile slice. In particular, a gather index loaded from
// query-dependent state cannot be lifted out of the per-query computation.
bool IsTiledBy(const Array<Range> &ranges, const Var &index) {
  arith::Analyzer analyzer;
  bool found = false;
  for (const Range &range : ranges) {
    if (SideEffect(range->min) != CallEffectKind::kPure ||
        !is_const_int(range->extent)) {
      return false;
    }
    if (Uses(range->min, index)) {
      if (found || !analyzer.CanProveEqual(range->min, index * range->extent)) {
        return false;
      }
      found = true;
    }
  }
  return found;
}

bool IsFullTile(const Array<Range> &ranges, const Buffer &buffer) {
  if (ranges.size() != buffer->shape.size()) {
    return false;
  }
  arith::Analyzer analyzer;
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (!is_zero(ranges[i]->min) ||
        !analyzer.CanProveEqual(ranges[i]->extent, buffer->shape[i])) {
      return false;
    }
  }
  return true;
}

// Parse only ordinary synchronous tile APIs. Explicit async operations and
// user-managed barriers have ordering contracts across statements.
TileOperator GetTileOp(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateNode>();
  const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
  if (!call ||
      (!call->op.same_as(Copy::Get()) && !call->op.same_as(Gemm::Get()) &&
       !call->op.same_as(Fill::Get()) && !call->op.same_as(ReduceOp::Get()))) {
    return {};
  }
  for (const PrimExpr &arg : call->args) {
    if (SideEffect(arg) > CallEffectKind::kReadState) {
      return {};
    }
  }
  return ParseOperator(GetRef<Call>(call));
}

struct AttentionLoop {
  Array<Stmt> init, pre_value, post_value, finish;
  For loop;
  Buffer query, key, value;
  Stmt key_load, value_load;

  bool Match(const SBlock &block, const Var &bx) {
    const auto *seq = block->body.as<SeqStmtNode>();
    if (!seq || block->init.defined() || !block->match_buffers.empty() ||
        !block->reads.empty() || !block->writes.empty()) {
      return false;
    }
    // Layout maps, manual warp schedules and cluster annotations describe
    // the original allocations or statement identities.
    for (const auto &[name, _] : block->annotations) {
      if (name != attr::kLaunchThreads) {
        return false;
      }
    }
    for (const Buffer &buffer : block->alloc_buffers) {
      if (!IsSharedBuffer(buffer) && !IsFragmentBuffer(buffer)) {
        return false;
      }
      allocated_.insert(buffer);
    }

    // TIRX represents e.g. the causal trip count as a preceding scalar Bind.
    // Resolve it before checking whether a copy or loop bound depends on bx.
    Map<Var, PrimExpr> bindings;
    for (Stmt stmt : seq->seq) {
      if (!bindings.empty()) {
        stmt = Substitute(stmt, bindings);
      }
      if (const auto *bind = stmt.as<BindNode>()) {
        if (!bind->var.dtype().is_int() ||
            SideEffect(bind->value) != CallEffectKind::kPure) {
          return false;
        }
        bindings.Set(bind->var, bind->value);
      } else if (const auto *f = stmt.as<ForNode>();
                 f && f->kind == ForKind::kSerial) {
        if (loop.defined() || !is_zero(f->min) || !f->HasTrivialStep() ||
            SideEffect(f->extent) != CallEffectKind::kPure ||
            HasExplicitPipelineSchedule(f)) {
          return false;
        }
        loop = GetRef<For>(f);
      } else {
        (loop.defined() ? finish : init).push_back(stmt);
      }
    }
    return loop.defined() && MatchInit_(bx) && MatchLoop_(bx) &&
           MatchOutput_(bx);
  }

private:
  bool IsFragment_(const Buffer &buffer) const {
    return IsFragmentBuffer(buffer) && allocated_.count(buffer);
  }

  // Only pointwise fragment math may be interleaved across queries. This
  // excludes extra shared/global stores, atomics and synchronization.
  bool IsFragmentMath_(const Stmt &stmt) const {
    if (!stmt.as<ForNode>()) {
      return false;
    }
    bool valid = true;
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (const auto *f = node.as<ForNode>()) {
        valid &= f->kind == ForKind::kParallel;
      } else if (const auto *store = node.as<BufferStoreNode>()) {
        valid &= IsFragment_(store->buffer);
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        valid &= IsFragment_(load->buffer);
      } else if (const auto *call = node.as<CallNode>()) {
        valid &= SideEffect(GetRef<Call>(call)) <= CallEffectKind::kReadState;
      } else if (node.as<StmtNode>() && !node.as<BindNode>() &&
                 !node.as<SeqStmtNode>()) {
        valid = false;
      }
    });
    return valid;
  }

  bool IsLoad_(const Copy &copy, const Var &axis) const {
    return IsGlobalBuffer(copy->src) && IsSharedBuffer(copy->dst) &&
           allocated_.count(copy->dst) && !copy->dst_block.defined() &&
           IsTiledBy(copy->src_range, axis) &&
           IsFullTile(copy->dst_range, copy->dst);
  }

  bool MatchInit_(const Var &bx) {
    for (const Stmt &stmt : init) {
      TileOperator op = GetTileOp(stmt);
      if (const auto *fill = op.as<FillNode>()) {
        if (!IsFragment_(fill->dst) ||
            SideEffect(fill->value) != CallEffectKind::kPure) {
          return false;
        }
      } else if (auto copy = op.as<Copy>()) {
        if (query.defined() || !IsLoad_(copy.value(), bx)) {
          return false;
        }
        query = copy.value()->dst;
        inputs_.insert(copy.value()->src);
      } else if (!IsFragmentMath_(stmt)) {
        return false;
      }
    }
    return query.defined();
  }

  bool MatchLoop_(const Var &bx) {
    const auto *seq = loop->body.as<SeqStmtNode>();
    if (!seq) {
      return false;
    }
    BufferSet loaded;
    Buffer scores, probabilities;
    bool has_max = false, has_sum = false;
    bool seen_value = false;
    for (const Stmt &stmt : seq->seq) {
      TileOperator op = GetTileOp(stmt);
      if (auto copy = op.as<Copy>()) {
        const Copy &c = copy.value();
        if (IsLoad_(c, loop->loop_var)) {
          if (Uses(stmt, bx) || c->dst.same_as(query) ||
              !loaded.insert(c->dst).second) {
            return false;
          }
          inputs_.insert(c->src);
          if (!key_load.defined()) {
            key_load = stmt;
          } else if (!value_load.defined()) {
            value_load = stmt;
            seen_value = true;
          } else {
            return false;
          }
          continue;
        }
        if (!IsFragment_(c->src) || !IsFragment_(c->dst)) {
          return false;
        }
        if (c->src.same_as(scores)) {
          probabilities = c->dst;
        }
      } else if (const auto *gemm = op.as<GemmNode>()) {
        if (!loaded.count(gemm->b_) || !IsFragment_(gemm->c_) ||
            gemm->transA_ || gemm->mbar_.defined() || gemm->wgWait_ != 0) {
          return false;
        }
        if (!scores.defined() && gemm->a_.same_as(query) && gemm->transB_) {
          key = gemm->b_;
          scores = gemm->c_;
          probabilities = scores;
        } else if (has_max && has_sum && !value.defined() && !gemm->transB_ &&
                   gemm->a_.same_as(probabilities) && !gemm->b_.same_as(key)) {
          value = gemm->b_;
          accumulator_ = gemm->c_;
        } else {
          return false;
        }
      } else if (const auto *reduce = op.as<ReduceOpNode>()) {
        if (!reduce->src.same_as(scores) || !IsFragment_(reduce->dst) ||
            reduce->dim != 1) {
          return false;
        }
        has_max |= reduce->type->IsMax();
        has_sum |= reduce->type->IsSum();
      } else if (const auto *fill = op.as<FillNode>()) {
        if (!IsFragment_(fill->dst) ||
            SideEffect(fill->value) != CallEffectKind::kPure) {
          return false;
        }
      } else if (!IsFragmentMath_(stmt)) {
        return false;
      }
      if (seen_value) {
        post_value.push_back(stmt);
      } else {
        pre_value.push_back(stmt);
      }
    }
    return key_load.defined() && value_load.defined() && value.defined() &&
           !pre_value.empty() && !post_value.empty();
  }

  bool MatchOutput_(const Var &bx) const {
    Buffer result = accumulator_;
    for (const Stmt &stmt : finish) {
      if (IsFragmentMath_(stmt)) {
        continue;
      }
      TileOperator op = GetTileOp(stmt);
      const auto *copy = op.as<CopyNode>();
      if (!copy || !copy->src.same_as(result) || copy->dst_block.defined()) {
        return false;
      }
      if (IsGlobalBuffer(copy->dst)) {
        return stmt.same_as(finish.back()) && !inputs_.count(copy->dst) &&
               IsTiledBy(copy->dst_range, bx);
      }
      if (!IsSharedBuffer(copy->dst) || !allocated_.count(copy->dst) ||
          !IsFullTile(copy->dst_range, copy->dst)) {
        return false;
      }
      result = copy->dst;
    }
    return false;
  }

  BufferSet allocated_, inputs_;
  Buffer accumulator_;
};

Stmt Guard(const PrimExpr &condition, Stmt body) {
  if (is_one(condition)) {
    return body;
  }
  return IfThenElse(condition, std::move(body));
}

// Expand the query group statically, keeping every GEMM's operand rank and
// shape intact for layout inference. Only the K/V producers are shared.
SBlock GroupQueries(SBlock block, const AttentionLoop &attention,
                    const IterVar &axis, const PrimExpr &grid, int group_size) {
  const Var &bx = axis->var;
  For loop = attention.loop;
  arith::Analyzer analyzer;
  analyzer.Bind(bx, axis->dom);
  bool causal = Uses(loop->extent, bx);
  PrimExpr extent = causal ? make_zero(loop->extent.dtype()) : loop->extent;
  Array<Buffer> buffers = block->alloc_buffers;
  std::vector<BufferRemap> remaps(group_size);
  Array<PrimExpr> active_conditions;
  Array<Stmt> init, finish;
  for (int i = 0; i < group_size; ++i) {
    PrimExpr tile = bx * group_size + i;
    PrimExpr valid = i == 0 ? const_true() : analyzer.Simplify(tile < grid);
    Map<Var, PrimExpr> indices{{bx, tile}};
    if (i != 0) {
      String suffix = "_q" + std::to_string(i);
      for (const Buffer &buffer : block->alloc_buffers) {
        // Output staging is fully overwritten in each sequential epilogue.
        if (!buffer.same_as(attention.query) && !IsFragmentBuffer(buffer)) {
          continue;
        }
        Buffer clone = buffer;
        auto *n = clone.CopyOnWrite();
        n->data = buffer->data.copy_with_suffix(suffix);
        n->name = buffer->name + suffix;
        remaps[i].emplace(buffer, clone);
        buffers.push_back(clone);
      }
    }
    auto rewrite = [&](const Array<Stmt> &stmts) {
      return RemapBuffers(Substitute(SeqStmt::Flatten(stmts), indices),
                          remaps[i]);
    };
    init.push_back(Guard(valid, rewrite(attention.init)));
    finish.push_back(Guard(valid, rewrite(attention.finish)));

    PrimExpr active = valid;
    if (causal) {
      // Each query has its own causal horizon. An absent tail tile must
      // neither extend the K/V loop nor update any online-softmax state.
      PrimExpr end = Substitute(loop->extent, indices);
      end = analyzer.Simplify(if_then_else(valid, end, make_zero(end.dtype())));
      extent = analyzer.Simplify(max(extent, end));
      active = loop->loop_var < end;
    }
    active_conditions.push_back(active);
  }
  loop.CopyOnWrite()->extent = extent;
  Array<Stmt> grouped_loop;
  grouped_loop.push_back(attention.key_load);
  for (int i = 0; i < group_size; ++i) {
    PrimExpr tile = bx * group_size + i;
    PrimExpr active = active_conditions[i];
    Map<Var, PrimExpr> indices{{bx, tile}};
    auto rewrite_loop = [&](const Array<Stmt> &stmts) {
      return Guard(active,
                   RemapBuffers(Substitute(SeqStmt::Flatten(stmts), indices),
                                remaps[i]));
    };
    grouped_loop.push_back(rewrite_loop(attention.pre_value));
  }
  grouped_loop.push_back(attention.value_load);
  for (int i = 0; i < group_size; ++i) {
    PrimExpr tile = bx * group_size + i;
    PrimExpr active = active_conditions[i];
    Map<Var, PrimExpr> indices{{bx, tile}};
    auto rewrite_loop = [&](const Array<Stmt> &stmts) {
      return Guard(active,
                   RemapBuffers(Substitute(SeqStmt::Flatten(stmts), indices),
                                remaps[i]));
    };
    grouped_loop.push_back(rewrite_loop(attention.post_value));
  }
  loop.CopyOnWrite()->body = SeqStmt::Flatten(grouped_loop);
  block.CopyOnWrite()->alloc_buffers = std::move(buffers);
  // The cloned parallel loops and their nested scalar binds need fresh defs.
  block.CopyOnWrite()->body = ConvertSSA(SeqStmt::Flatten(init, loop, finish));
  return block;
}

class TileGroupingRewriter : public StmtMutator {
public:
  explicit TileGroupingRewriter(int group_size) : group_size_(group_size) {}

private:
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    auto axis = op->node.as<IterVar>();
    if (op->attr_key != tirx::attr::thread_extent || !axis ||
        axis.value()->thread_tag != "blockIdx.x") {
      return StmtMutator::VisitStmt_(op);
    }
    AttrStmt launch = GetRef<AttrStmt>(op);
    IterVar x = axis.value();
    int size = group_size_;
    if (const int64_t *grid = as_const_int(op->value)) {
      if (*grid <= 1) {
        return launch;
      }
      size = static_cast<int>(std::min<int64_t>(*grid, size));
    }

    // Only coarsen a complete launch. A sibling outside the device block
    // would otherwise lose executions when the grid shrinks.
    Stmt body = op->body;
    std::vector<AttrStmt> nest;
    while (const auto *attr = body.as<AttrStmtNode>()) {
      if (attr->attr_key != tirx::attr::thread_extent ||
          Uses(attr->value, x->var)) {
        return launch;
      }
      nest.push_back(GetRef<AttrStmt>(attr));
      body = attr->body;
    }
    auto realize = body.as<SBlockRealize>();
    AttentionLoop attention;
    if (!realize || !IsDeviceMainBlock(realize.value()->block.get()) ||
        !is_one(realize.value()->predicate) ||
        !realize.value()->iter_values.empty() ||
        !attention.Match(realize.value()->block, x->var)) {
      return launch;
    }

    PrimExpr extent = ceildiv(op->value, make_const(op->value.dtype(), size));
    x.CopyOnWrite()->dom =
        Range::FromMinExtent(make_zero(x->var.dtype()), extent);
    SBlockRealize grouped = realize.value();
    grouped.CopyOnWrite()->block =
        GroupQueries(grouped->block, attention, x, op->value, size);
    body = grouped;
    for (auto it = nest.rbegin(); it != nest.rend(); ++it) {
      it->CopyOnWrite()->body = std::move(body);
      body = *it;
    }
    return AttrStmt(x, op->attr_key, extent, body, op->span);
  }

  int group_size_;
};

} // namespace

tvm::transform::Pass TileGrouping() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      tvm::transform::PassContext ctx) {
    Integer factor =
        ctx->GetConfig<Integer>(kScheduleTileGrouping, Integer(1)).value();
    ICHECK(!factor->dtype.is_bool() && factor->value > 0 &&
           factor->value <= std::numeric_limits<int>::max())
        << kScheduleTileGrouping << " requires a positive 32-bit integer";
    // Explicit stage/order lists refer to the original statement positions.
    if (factor->value == 1 || ctx->config.count(kSchedulePipelineStage) ||
        ctx->config.count(kSchedulePipelineOrder)) {
      return func;
    }
    Stmt body =
        TileGroupingRewriter(static_cast<int>(factor->value))(func->body);
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "tl.TileGrouping",
                                             {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.cuda.transform.TileGrouping", TileGrouping);
}

} // namespace tl
} // namespace tvm
