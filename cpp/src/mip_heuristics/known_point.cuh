/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>

#include <mip_heuristics/problem/problem.cuh>
#include <mip_heuristics/solution/solution.cuh>
#include <mip_heuristics/utils.cuh>

#include <utilities/logger.hpp>

#include <cmath>
#include <limits>

namespace cuopt::mathematical_optimization::mip {

// True when objective is better than sol's objective by more than min_improvement, or when sol
// holds no point.
template <typename i_t, typename f_t>
bool improves_on_solution(f_t objective,
                          const mip_solution_t<i_t, f_t>& sol,
                          bool is_maximization,
                          f_t min_improvement = 0)
{
  const auto status = sol.get_termination_status();
  if (sol.get_solution().is_empty() || (status != mip_termination_status_t::FeasibleFound &&
                                        status != mip_termination_status_t::Optimal &&
                                        status != mip_termination_status_t::Unbounded)) {
    return true;
  }
  return is_maximization ? objective > sol.get_objective_value() + min_improvement
                         : objective < sol.get_objective_value() - min_improvement;
}

// Replaces sol with an original-space assignment when the assignment is feasible on
// full_problem, within the limits of is_accepted and improves on sol by more than min_improvement.
// The limits alone decide when sol has no point, as they do for the point of the solver.
// Returns true if sol was replaced.
template <typename i_t, typename f_t, typename assignment_t, typename accept_t>
bool use_original_space_solution_if_better(problem_t<i_t, f_t>& full_problem,
                                           const assignment_t& assignment,
                                           bool is_maximization,
                                           f_t min_improvement,
                                           double total_presolve_time,
                                           bool relaxation_unbounded,
                                           const accept_t& is_accepted,
                                           mip_solution_t<i_t, f_t>& sol)
{
  // The initial solution validation skips empty vectors.
  if (static_cast<i_t>(assignment.size()) != full_problem.n_variables) { return false; }
  solution_t<i_t, f_t> candidate(full_problem);
  candidate.copy_new_assignment(assignment);
  // Infinite or NaN entries can pass the bound validation and make the objective non-finite.
  if (!all_finite(candidate.handle_ptr, candidate.assignment)) { return false; }
  if (!candidate.compute_feasibility() && !sol.get_solution().is_empty()) { return false; }
  // Large finite entries can still overflow the objective.
  const f_t objective = candidate.get_user_objective();
  if (!std::isfinite(objective)) { return false; }
  if (!improves_on_solution(objective, sol, is_maximization, min_improvement)) { return false; }
  if (!is_accepted(candidate.assignment, candidate.handle_ptr->get_stream())) { return false; }
  auto stats          = sol.get_stats();
  stats.presolve_time = total_presolve_time;
  if (sol.get_termination_status() == mip_termination_status_t::Infeasible) {
    // The point disproves the claim, and the bound that came with it
    CUOPT_LOG_INFO(
      "A feasible solution contradicts \"infeasible\": it is returned without a bound");
    stats.set_solution_bound(is_maximization ? std::numeric_limits<f_t>::infinity()
                                             : -std::numeric_limits<f_t>::infinity());
  }
  if (sol.get_termination_status() == mip_termination_status_t::UnboundedOrInfeasible) {
    CUOPT_LOG_INFO("There is a feasible solution, so the problem is unbounded");
  }
  candidate.post_process_completed = true;
  if (relaxation_unbounded) { candidate.set_relaxation_unbounded(); }
  sol = candidate.get_solution(true, stats, false);
  return true;
}

}  // namespace cuopt::mathematical_optimization::mip
