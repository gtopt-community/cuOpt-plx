/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <dual_simplex/initial_basis.hpp>
#include <dual_simplex/phase2.hpp>
#include <dual_simplex/presolve.hpp>
#include <dual_simplex/solution.hpp>
#include <dual_simplex/solve.hpp>
#include <dual_simplex/user_problem.hpp>
#include <math_optimization/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex {

enum class crossover_status_t : int8_t {
  OPTIMAL          = 0,
  PRIMAL_FEASIBLE  = 1,
  DUAL_FEASIBLE    = 2,
  TIME_LIMIT       = 3,
  NUMERICAL_ISSUES = 4,
  CONCURRENT_LIMIT = 5,
};

const char* crossover_status_name(crossover_status_t status);

// What crossover() really ran, for callers that silence its log.
struct crossover_info_t {
  int backend{0};               // backend that gave the result (0 native, 1 highs, 2 off)
  std::string fallback_reason;  // why the requested highs backend was not used; else empty
  std::string detail;           // highs: status and violations of a vertex that is not optimal
};

// Test hook, default off: crossover() returns this status at once, whatever the backend, so the
// callers' handling of a failed crossover is testable (failures on real LPs depend on the GPU).
// Hidden: only a program that links cuOpt statically (the unit tests) can set it; the shared
// library does not export it and reads no environment variable for it.
__attribute__((visibility("hidden"))) inline std::optional<crossover_status_t>
  forced_crossover_status_for_tests;

// Test hook, default off, hidden as the one above: the clean-up takes this as the end of its dual
// phase 1, so that a time limit or a halt there is testable without a clock.
__attribute__((visibility("hidden"))) inline std::optional<dual_status_t>
  forced_dual_phase1_status_for_tests;

// cuOpt variable status of a HiGHS basis status (HIGHS_XOVER_BASIS_*) for a
// column with bounds [lower, upper]; basic stays basic even when fixed.
variable_status_t from_highs_basis_status(int32_t status,
                                          double lower,
                                          double upper,
                                          double fixed_tol);

// The LP status of a barrier (or PDLP) solve whose crossover ended with `status`: OPTIMAL only
// for an optimal vertex. A crossover that stops short (primal or dual feasible only, numerical
// trouble) is NUMERICAL_ISSUES, so that a requested vertex never fails silently.
inline lp_status_t lp_status_after_crossover(crossover_status_t status)
{
  switch (status) {
    case crossover_status_t::OPTIMAL: return lp_status_t::OPTIMAL;
    case crossover_status_t::TIME_LIMIT: return lp_status_t::TIME_LIMIT;
    case crossover_status_t::CONCURRENT_LIMIT: return lp_status_t::CONCURRENT_LIMIT;
    default: return lp_status_t::NUMERICAL_ISSUES;
  }
}

template <typename i_t, typename f_t>
crossover_status_t crossover(const lp_problem_t<i_t, f_t>& problem,
                             const simplex_solver_settings_t<i_t, f_t>& settings,
                             const lp_solution_t<i_t, f_t>& initial_solution,
                             f_t start_time,
                             lp_solution_t<i_t, f_t>& solution,
                             std::vector<variable_status_t>& vstatus,
                             crossover_info_t* info = nullptr);

}  // namespace cuopt::mathematical_optimization::simplex
