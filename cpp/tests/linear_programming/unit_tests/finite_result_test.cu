/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <math_optimization/finite_result.cuh>

#include <utilities/copy_helpers.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::test {

namespace {

constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();
constexpr double k_inf = std::numeric_limits<double>::infinity();

pdlp_termination_status_t lp_status_of(const std::vector<double>& x,
                                       double objective,
                                       pdlp_termination_status_t status,
                                       const std::vector<double>& y = {},
                                       const std::vector<double>& z = {},
                                       bool has_duals               = true)
{
  const raft::handle_t handle{};
  const auto stream = handle.get_stream();
  auto primal       = cuopt::device_copy(x, stream);
  auto dual         = cuopt::device_copy(y, stream);
  auto reduced_cost = cuopt::device_copy(z, stream);
  using solution_t  = optimization_problem_solution_t<int, double>;
  std::vector<typename solution_t::additional_termination_information_t> info(1);
  info[0].primal_objective = objective;
  solution_t solution(primal, dual, reduced_cost, "", {}, {}, std::move(info), {status});
  reject_non_finite_point(solution, stream, has_duals);
  return solution.get_termination_status();
}

mip_termination_status_t mip_status_of(const std::vector<double>& x,
                                       double objective,
                                       mip_termination_status_t status)
{
  const raft::handle_t handle{};
  const auto stream = handle.get_stream();
  solver_stats_t<int, double> stats;
  stats.set_solution_bound(-3.0);
  mip_solution_t<int, double> solution(
    cuopt::device_copy(x, stream), {}, objective, 0.0, status, 0.0, 0.0, 0.0, stats);
  reject_non_finite_point(solution, stream);
  EXPECT_EQ(solution.get_solution_bound(), -3.0);
  if (solution.get_termination_status() == mip_termination_status_t::NumericalError) {
    EXPECT_EQ(solution.get_solution().size(), 0);
  } else {
    EXPECT_EQ(solution.get_solution().size(), x.size());
  }
  return solution.get_termination_status();
}

}  // namespace

TEST(finite_result, lp)
{
  using enum pdlp_termination_status_t;
  EXPECT_EQ(lp_status_of({1, 2, 3}, 6, Optimal), Optimal);
  EXPECT_EQ(lp_status_of({}, 0, Optimal), Optimal);
  for (const double bad : {k_nan, k_inf, -k_inf}) {
    EXPECT_EQ(lp_status_of({bad, 2, 3}, 6, Optimal), NumericalError);
    EXPECT_EQ(lp_status_of({1, 2, bad}, 6, Optimal), NumericalError);
    EXPECT_EQ(lp_status_of({1, 2, bad}, 6, PrimalFeasible), NumericalError);
    EXPECT_EQ(lp_status_of({1, 2, 3}, bad, Optimal), NumericalError);
    // These claim no solution
    EXPECT_EQ(lp_status_of({1, 2, bad}, bad, PrimalInfeasible), PrimalInfeasible);
    EXPECT_EQ(lp_status_of({1, 2, bad}, bad, TimeLimit), TimeLimit);
    // Optimal needs finite dual values and reduced costs, a feasible point does not
    EXPECT_EQ(lp_status_of({1, 2, 3}, 6, Optimal, {4, bad}, {0, 0, 0}), NumericalError);
    EXPECT_EQ(lp_status_of({1, 2, 3}, 6, Optimal, {4, 5}, {0, bad, 0}), NumericalError);
    EXPECT_EQ(lp_status_of({1, 2, 3}, 6, PrimalFeasible, {4, bad}, {0, 0, 0}), PrimalFeasible);
    EXPECT_EQ(lp_status_of({1, 2, 3}, 6, Optimal, {4, bad}, {bad, 0, 0}, false), Optimal);
  }
}

TEST(finite_result, mip)
{
  using enum mip_termination_status_t;
  EXPECT_EQ(mip_status_of({1, 2, 3}, 6, Optimal), Optimal);
  EXPECT_EQ(mip_status_of({}, 0, Optimal), Optimal);
  for (const double bad : {k_nan, k_inf, -k_inf}) {
    EXPECT_EQ(mip_status_of({bad, 2, 3}, 6, Optimal), NumericalError);
    EXPECT_EQ(mip_status_of({1, 2, bad}, 6, Optimal), NumericalError);
    EXPECT_EQ(mip_status_of({1, 2, bad}, 6, FeasibleFound), NumericalError);
    EXPECT_EQ(mip_status_of({1, 2, 3}, bad, Optimal), NumericalError);
    EXPECT_EQ(mip_status_of({1, 2, 3}, bad, Unbounded), Unbounded);
  }
}

}  // namespace cuopt::mathematical_optimization::test
