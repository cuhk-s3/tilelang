/*!
 * \file tl/config.h
 * \brief TileLang configuration utilities.
 */

#ifndef TVM_TL_CONFIG_H_
#define TVM_TL_CONFIG_H_

#include "support/check.h"
#include <tvm/ffi/extra/json.h>
#include <tvm/ffi/optional.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/transform.h>

#include <string>

namespace tvm {
namespace tl {
namespace tl_config {

/*!
 * \brief Check if reducer plan decision logging is enabled. When on,
 * ReducerPlanAndMaterialize logs each epoch's chosen physical plan and the
 * narrow-plan rejection reason at INFO level (always DLOG'd otherwise).
 */
inline bool ReducerPlanVerboseEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt
      ->GetConfig("tl.enable_reducer_plan_verbose", ffi::Optional<Bool>())
      .value_or(Bool(false));
}

/*!
 * \brief The cost model that ranks free-mode layout attempts. Valid
 *  values: "register-count" (default — total fragment register slots) and
 *  "io-aware" (bytes x vector-width/coalescing over fragment<->global
 *  traffic, registers as tiebreak).
 */
inline std::string LayoutCostModelName() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt->GetConfig("tl.layout_cost_model", ffi::Optional<ffi::String>())
      .value_or(ffi::String("register-count"));
}

/*! \brief Selection and recording controls for free-mode layout attempts. */
struct LayoutSelectionConfig {
  bool manual{false};
  int64_t default_candidate{0};
  ffi::Map<ffi::String, Integer> choices;
  std::string dump_dir;

  static LayoutSelectionConfig Current() {
    auto ctxt = tvm::transform::PassContext::Current();
    LayoutSelectionConfig config;
    std::string selection =
        ctxt->GetConfig("tl.layout_selection", ffi::Optional<ffi::String>())
            .value_or(ffi::String("auto"));
    ICHECK(selection == "auto" || selection == "manual")
        << "tl.layout_selection must be auto or manual, got " << selection;
    config.manual = selection == "manual";
    config.default_candidate =
        ctxt->GetConfig("tl.layout_default_candidate", ffi::Optional<Integer>())
            .value_or(Integer(0))
            .IntValue();
    ICHECK_GE(config.default_candidate, 0)
        << "tl.layout_default_candidate must be nonnegative";
    std::string serialized_choices =
        ctxt->GetConfig("tl.layout_choices", ffi::Optional<ffi::String>())
            .value_or(ffi::String("{}"));
    ffi::String json_error;
    ffi::json::Value parsed_choices =
        ffi::json::Parse(serialized_choices, &json_error);
    ICHECK(json_error.empty())
        << "Failed to parse tl.layout_choices JSON: " << json_error;
    auto choices = parsed_choices.as<ffi::json::Object>();
    ICHECK(choices.has_value())
        << "tl.layout_choices must be a JSON object, got: "
        << serialized_choices;
    for (const auto &[component, candidate] : choices.value()) {
      config.choices.Set(component.cast<ffi::String>(),
                         Integer(candidate.cast<int64_t>()));
    }
    ICHECK(config.manual || config.choices.empty())
        << "tl.layout_choices requires tl.layout_selection=manual";
    for (const auto &[component, candidate] : config.choices) {
      std::string key = component;
      ICHECK(!key.empty() && (key == "0" || key.front() != '0') &&
             key.find_first_not_of("0123456789") == std::string::npos)
          << "Invalid component number in tl.layout_choices " << key;
      ICHECK_GE(candidate.IntValue(), 0)
          << "tl.layout_choices candidate must be nonnegative";
    }
    config.dump_dir =
        ctxt->GetConfig("tl.layout_dump_dir", ffi::Optional<ffi::String>())
            .value_or(ffi::String(""));
    return config;
  }

  int64_t CandidateFor(int component) const {
    return choices.Get(ffi::String(std::to_string(component)))
        .value_or(Integer(default_candidate))
        .IntValue();
  }
};

/*!
 * \brief Check if vectorize planner verbose output is enabled.
 */
inline bool VectorizePlannerVerboseEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt
      ->GetConfig("tl.enable_vectorize_planner_verbose", ffi::Optional<Bool>())
      .value_or(Bool(false));
}

/*!
 * \brief The ``#line`` emission level from ``tl.emit_line_directives``.
 *
 * Returns 0 when disabled (default), 1 for one directive per spanned
 * statement, and 2 or more when every emitted source line is re-anchored. The
 * name is kept for the existing call sites; a bool config value is legalized
 * to 0 or 1 by the pass-config layer.
 *
 * This reads the pass config only. Environment defaults such as
 * ``TILELANG_EMIT_LINE_DIRECTIVES`` are folded into pass configs by
 * normalize_pass_configs() on the Python side, which also makes them part of
 * the kernel cache key.
 */
inline int EmitLineDirectivesEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return static_cast<int>(
      ctxt->GetConfig("tl.emit_line_directives", ffi::Optional<Integer>())
          .value_or(Integer(0))
          .IntValue());
}

} // namespace tl_config
} // namespace tl
} // namespace tvm

#endif // TVM_TL_CONFIG_H_
