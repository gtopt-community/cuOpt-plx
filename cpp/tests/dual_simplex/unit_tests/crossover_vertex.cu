/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Barrier + crossover must return a vertex: the nonbasic variables on their bounds and the
// objective of that basic solution. Before the fix the crossover kept the barrier values of the
// nonbasic variables (up to 1e-6 off their bounds), so afiro reported -464.7531367558 instead of
// the optimal vertex -464.7531428571 (relative 1.3e-8), and larger LPs more.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

double solve_objective(const io::mps_data_model_t<int, double>& problem, method_t method)
{
  const raft::handle_t handle{};
  auto settings      = pdlp_solver_settings_t<int, double>{};
  settings.method    = method;
  settings.crossover = true;
  settings.presolver = presolver_t::None;
  auto solution      = solve_lp(&handle, problem, settings);
  EXPECT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  return solution.get_objective_value();
}

}  // namespace

TEST(crossover_vertex, afiro_barrier_crossover_objective_is_the_vertex)
{
  auto path = cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto problem              = io::read_mps<int, double>(path, true);
  constexpr double vertex   = -464.75314285714285;
  const double dual_simplex = solve_objective(problem, method_t::DualSimplex);
  const double barrier      = solve_objective(problem, method_t::Barrier);
  EXPECT_NEAR(dual_simplex, vertex, 1e-9 * std::abs(vertex));
  EXPECT_NEAR(barrier, vertex, 1e-9 * std::abs(vertex));
}

// The LP of cuopt issue #2478: the solution was x = 6.1e-9, y = 1.99999999, z = 6.6e-9
TEST(crossover_vertex, issue_2478_nonbasic_variables_are_on_their_bounds)
{
  const auto problem = io::read_lp_from_string<int, double>(R"(
Minimize
 obj: 3 x + 2 y + 4 z
Subject To
 c1: x + y + z >= 2
 c2: x + 3 y + 2 z >= 3
Bounds
 0 <= x <= 5
 0 <= y <= 5
 0 <= z <= 5
End
)");
  const raft::handle_t handle{};
  auto settings       = pdlp_solver_settings_t<int, double>{};
  settings.method     = method_t::Barrier;
  settings.crossover  = true;
  settings.presolver  = presolver_t::None;
  const auto solution = solve_lp(&handle, problem, settings);
  ASSERT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  const auto x = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  EXPECT_EQ(x[0], 0.0);
  EXPECT_DOUBLE_EQ(x[1], 2.0);
  EXPECT_EQ(x[2], 0.0);
}

TEST(crossover_vertex, afiro_pdlp_crossover_objective_is_the_vertex)
{
  auto path = cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto problem            = io::read_mps<int, double>(path, true);
  constexpr double vertex = -464.75314285714285;
  EXPECT_NEAR(solve_objective(problem, method_t::PDLP), vertex, 1e-9 * std::abs(vertex));
}

}  // namespace cuopt::mathematical_optimization::simplex::test
