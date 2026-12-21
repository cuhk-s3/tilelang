/*!
 * \file buffer_versions.h
 * \brief CUDA shared-memory ring sizes for software and warp pipelines.
 */
#ifndef TVM_TL_CUDA_TRANSFORM_BUFFER_VERSIONS_H_
#define TVM_TL_CUDA_TRANSFORM_BUFFER_VERSIONS_H_

#include <algorithm>
#include <limits>

#include <tvm/ir/transform.h>

#include "cuda/op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

// Single-slot storage may carry state across iterations. Only extend rings
// already selected by dependence analysis, never shrink their live ranges.
inline int CudaBufferVersions(int required) {
  auto ctx = tvm::transform::PassContext::Current();
  auto versions = ctx->GetConfig<Integer>(kScheduleBufferVersions);
  if (!versions.defined()) {
    return required;
  }
  int64_t count = versions.value()->value;
  ICHECK(!versions.value()->dtype.is_bool() && count > 0 &&
         count <= std::numeric_limits<int>::max())
      << kScheduleBufferVersions << " requires a positive 32-bit integer";
  return required > 1 ? std::max(required, static_cast<int>(count)) : required;
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_CUDA_TRANSFORM_BUFFER_VERSIONS_H_
