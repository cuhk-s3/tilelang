/*!
 * \file if_stmt_binding.cc
 * \brief Bind the If Stmt to each Stmt in SeqStmt
 */

#include "support/check.h"
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/operator.h"
#include "../op/parallel.h"
#include "common/bind_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class IfStmtBindingRewriter : public StmtExprMutator {
public:
  static PrimFunc Apply(PrimFunc f) {
    IfStmtBindingRewriter rewriter;
    for (const auto &[_, buffer] : f->buffer_map) {
      rewriter.buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    f.CopyOnWrite()->body = rewriter(f->body);
    return f;
  }

private:
  class IfStmtAccessCollector : public StmtExprVisitor {
  public:
    explicit IfStmtAccessCollector(Map<Var, Buffer> buffer_data_to_buffer)
        : buffer_data_to_buffer_(std::move(buffer_data_to_buffer)) {}

    std::pair<Array<BufferRegion>, Array<BufferRegion>>
    Collect(const Stmt &stmt) {
      this->VisitStmt(stmt);
      return {std::move(reads_), std::move(writes_)};
    }

  private:
    void AddRead(const Buffer &buffer) {
      reads_.push_back(BufferRegion::FullRegion(buffer));
    }

    void AddWrite(const Buffer &buffer) {
      writes_.push_back(BufferRegion::FullRegion(buffer));
    }

    void AddAccess(const Buffer &buffer, int access_mask) {
      if (access_mask & kAccessRead) {
        AddRead(buffer);
      }
      if (access_mask & kAccessWrite) {
        AddWrite(buffer);
      }
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      AddWrite(op->buffer);
      StmtExprVisitor::VisitStmt_(op);
    }

    void VisitExpr_(const BufferLoadNode *op) final {
      AddRead(op->buffer);
      StmtExprVisitor::VisitExpr_(op);
    }

    void VisitExpr_(const CallNode *op) final {
      if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
        if (const auto *parallel = tile_op.as<ParallelOpNode>()) {
          this->VisitStmt(parallel->GetRoot());
        } else {
          AccessRegions access = tile_op->GetAccessRegions();
          reads_.insert(reads_.end(), access.reads.begin(), access.reads.end());
          writes_.insert(writes_.end(), access.writes.begin(),
                         access.writes.end());
        }
        StmtExprVisitor::VisitExpr_(op);
        return;
      }
      if (op->op.same_as(builtin::address_of())) {
        if (const auto *load = op->args[0].as<BufferLoadNode>()) {
          AddRead(load->buffer);
        } else if (const auto *var_node = op->args[0].as<VarNode>()) {
          auto it = buffer_data_to_buffer_.find(GetRef<Var>(var_node));
          if (it != buffer_data_to_buffer_.end()) {
            AddRead((*it).second);
          }
        }
      } else if (op->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(op->args.size(), 3U);
        const auto *load = op->args[0].as<BufferLoadNode>();
        ICHECK(load) << "tl.access_ptr base must be a BufferLoad";
        AddAccess(load->buffer, GetConservativeAccessMask(op->args[2]));
        for (const PrimExpr &index : load->indices) {
          this->VisitExpr(index);
        }
        if (load->predicate.defined()) {
          this->VisitExpr(load->predicate.value());
        }
        this->VisitExpr(op->args[1]);
        this->VisitExpr(op->args[2]);
        return;
      } else if (op->op.same_as(builtin::tvm_access_ptr())) {
        if (op->args.size() > 1) {
          if (const auto *var_node = op->args[1].as<VarNode>()) {
            auto it = buffer_data_to_buffer_.find(GetRef<Var>(var_node));
            if (it != buffer_data_to_buffer_.end()) {
              const int access_mask =
                  op->args.size() == 5U ? GetConservativeAccessMask(op->args[4])
                                        : kAccessReadWrite;
              AddAccess((*it).second, access_mask);
            }
          }
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    Map<Var, Buffer> buffer_data_to_buffer_;
    Array<BufferRegion> reads_;
    Array<BufferRegion> writes_;
  };

  static Stmt MakeSeq(Array<Stmt> seq, Span span = Span()) {
    ICHECK(!seq.empty());
    return seq.size() == 1 ? seq[0] : SeqStmt(std::move(seq), span);
  }

  std::pair<Array<BufferRegion>, Array<BufferRegion>>
  CollectStmtAccessRegions(const Stmt &stmt) const {
    IfStmtAccessCollector collector(buffer_data_to_buffer_);
    return collector.Collect(stmt);
  }

  BufferSet CollectWriteBuffers(const Array<Stmt> &stmts) const {
    BufferSet write_buffers;
    for (const Stmt &stmt : stmts) {
      auto [_, writes] = CollectStmtAccessRegions(stmt);
      for (const BufferRegion &write : writes) {
        write_buffers.insert(write->buffer);
      }
    }
    return write_buffers;
  }

  Stmt GuardStmt(const PrimExpr &condition, const Stmt &stmt, Span span) const {
    return IfThenElse(condition, stmt, Stmt(), span);
  }

  Stmt GuardStmts(const Array<Stmt> &stmts, const PrimExpr &condition,
                  Span span) const {
    ICHECK(!stmts.empty());
    if (stmts.size() == 1) {
      return GuardStmt(condition, stmts[0], span);
    }

    Array<Stmt> guarded_stmts;
    PrimExpr guard_condition = condition;
    Var condition_snapshot("if_condition", condition.dtype(), span);
    Stmt condition_bind = Bind(condition_snapshot, condition, span);
    auto [condition_reads, _] = CollectStmtAccessRegions(condition_bind);
    const BufferSet write_buffers = CollectWriteBuffers(stmts);
    // Replay a read-only condition when no guarded body can change its inputs.
    // Otherwise preserve the original if's single condition evaluation.
    if (!IsReplayableScalarBind(condition_bind, condition_reads,
                                write_buffers)) {
      guarded_stmts.push_back(condition_bind);
      guard_condition = condition_snapshot;
    }
    for (const Stmt &stmt : stmts) {
      guarded_stmts.push_back(GuardStmt(guard_condition, stmt, span));
    }
    return MakeSeq(std::move(guarded_stmts), span);
  }

  Stmt BindIfStmt(const Stmt &body, const PrimExpr &condition,
                  Span span) const {
    if (auto seq_stmt = body.as<SeqStmtNode>()) {
      Array<Stmt> guarded_bodies;
      const size_t n = seq_stmt->seq.size();
      size_t i = 0;
      for (; i < n && !seq_stmt->seq[i].as<BindNode>(); ++i) {
        guarded_bodies.push_back(seq_stmt->seq[i]);
      }

      // A direct Bind is emitted as a C/CUDA declaration. Keep it and the
      // following statements in one lexical block, matching old LetStmt scope
      // semantics.
      if (i < n) {
        Array<Stmt> bind_scope;
        for (; i < n; ++i) {
          bind_scope.push_back(seq_stmt->seq[i]);
        }
        guarded_bodies.push_back(MakeSeq(std::move(bind_scope), span));
      }
      return GuardStmts(guarded_bodies, condition, span);
    }
    return GuardStmt(condition, body, span);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    auto condition = VisitExpr(op->condition);
    auto then_case = VisitStmt(op->then_case);
    Optional<Stmt> else_case = op->else_case;
    if (else_case.defined()) {
      Stmt new_else = VisitStmt(else_case.value());
      return IfThenElse(condition, then_case, new_else, op->span);
    }
    ICHECK(then_case.defined()) << "then_case must be defined";
    ICHECK(!else_case.defined()) << "else_case must be undefined";

    return BindIfStmt(then_case, condition, op->span);
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Array<Stmt> seq;
    std::vector<std::pair<Var, Optional<Buffer>>> old_bindings;

    auto register_buffer = [&](const Buffer &buffer) {
      old_bindings.emplace_back(buffer->data,
                                buffer_data_to_buffer_.Get(buffer->data));
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    };

    for (auto stmt : op->seq) {
      Stmt new_stmt = VisitStmt(stmt);
      seq.push_back(new_stmt);
      if (const auto *alloc = new_stmt.as<AllocBufferNode>()) {
        register_buffer(alloc->buffer);
      } else if (const auto *decl = new_stmt.as<DeclBufferNode>()) {
        register_buffer(decl->buffer);
      }
    }

    for (auto it = old_bindings.rbegin(); it != old_bindings.rend(); ++it) {
      if (it->second.defined()) {
        buffer_data_to_buffer_.Set(it->first, it->second.value());
      } else {
        buffer_data_to_buffer_.erase(it->first);
      }
    }
    return SeqStmt(std::move(seq), op->span);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    std::vector<std::pair<Var, Optional<Buffer>>> old_bindings;
    for (const Buffer &buffer : op->alloc_buffers) {
      old_bindings.emplace_back(buffer->data,
                                buffer_data_to_buffer_.Get(buffer->data));
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }

    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));

    for (auto it = old_bindings.rbegin(); it != old_bindings.rend(); ++it) {
      if (it->second.defined()) {
        buffer_data_to_buffer_.Set(it->first, it->second.value());
      } else {
        buffer_data_to_buffer_.erase(it->first);
      }
    }
    return block;
  }

  Map<Var, Buffer> buffer_data_to_buffer_;
};

using namespace tirx::transform;
tvm::transform::Pass IfStmtBinding() {
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    return IfStmtBindingRewriter::Apply(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.IfStmtBinding", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.IfStmtBinding", IfStmtBinding);
}

} // namespace tl
} // namespace tvm
