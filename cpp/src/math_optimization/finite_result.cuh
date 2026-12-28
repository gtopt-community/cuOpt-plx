/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>

#include <utilities/logger.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/logical.h>
#include <cuda/functional>
#include <cuda/stream>

#include <cmath>

namespace cuopt::mathematical_optimization {

template <typename f_t>
bool all_finite(const rmm::device_uvector<f_t>& values, cuda::stream_ref stream)
{
  return thrust::all_of(
    rmm::exec_policy(stream),
    values.begin(),
    values.end(),
    cuda::proclaim_return_type<bool>([] __device__(f_t value) -> bool { return isfinite(value); }));
}

// Last check before a result leaves the solver: a point with a value or an objective that is not
// finite is no solution, whatever the tests on it said, since NaN passes every "greater than".

// With has_duals the dual values and reduced costs of an optimal solution must be finite too. A
// solve with quadratic constraints returns none and marks them as NaN.
template <typename i_t, typename f_t>
void reject_non_finite_point(optimization_problem_solution_t<i_t, f_t>& solution,
                             cuda::stream_ref stream,
                             bool has_duals = true)
{
  // A batch holds several points and is only used inside of the solver
  if (solution.get_terminations_status().size() != 1) { return; }
  const auto status = solution.get_termination_status();
  if (status != pdlp_termination_status_t::Optimal &&
      status != pdlp_termination_status_t::PrimalFeasible) {
    return;
  }
  const bool needs_duals = has_duals && status == pdlp_termination_status_t::Optimal;
  if (std::isfinite(solution.get_objective_value()) &&
      all_finite(solution.get_primal_solution(), stream) &&
      (!needs_duals || (all_finite(solution.get_dual_solution(), stream) &&
                        all_finite(solution.get_reduced_cost(), stream)))) {
    return;
  }
  CUOPT_LOG_ERROR("The %s solution has values that are not finite: numerical error",
                  solution.get_termination_status_string().c_str());
  solution.set_termination_status(pdlp_termination_status_t::NumericalError);
}

template <typename i_t, typename f_t>
void reject_non_finite_point(mip_solution_t<i_t, f_t>& solution, cuda::stream_ref stream)
{
  const auto status = solution.get_termination_status();
  if (status != mip_termination_status_t::Optimal &&
      status != mip_termination_status_t::FeasibleFound) {
    return;
  }
  if (std::isfinite(solution.get_objective_value()) &&
      all_finite(solution.get_solution(), stream)) {
    return;
  }
  CUOPT_LOG_ERROR("The %s solution has values that are not finite: numerical error",
                  solution.get_termination_status_string().c_str());
  solution = mip_solution_t<i_t, f_t>(
    mip_termination_status_t::NumericalError, solution.get_stats(), stream);
}

}  // namespace cuopt::mathematical_optimization
