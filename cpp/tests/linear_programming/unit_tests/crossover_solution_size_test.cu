/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// PDLP + crossover returns vectors of the model's size. The crossover LP has one slack column
// per row, and its x / z (n_variables + n_constraints entries) were returned as is: the C API
// getters then wrote n + m doubles into the caller's n-sized buffer (heap corruption,
// "double free or corruption" / SIGSEGV in cuOptGetDualSolution), and PAPILO postsolve crashed
// in copy_from_reduced_to_original.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>

namespace cuopt::mathematical_optimization::test {

class crossover_solution_size : public ::testing::TestWithParam<std::pair<method_t, presolver_t>> {
};

TEST_P(crossover_solution_size, vectors_have_the_model_size)
{
  const auto [method, presolver] = GetParam();
  const auto path =
    cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto problem = io::read_mps<int, double>(path, true);
  const raft::handle_t handle{};
  auto settings      = pdlp_solver_settings_t<int, double>{};
  settings.method    = method;
  settings.crossover = true;
  settings.presolver = presolver;
  auto solution      = solve_lp(&handle, problem, settings);
  EXPECT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_NEAR(solution.get_objective_value(), -464.75314285714285, 1e-6);
  const auto n = static_cast<std::size_t>(problem.get_n_variables());
  const auto m = static_cast<std::size_t>(problem.get_n_constraints());
  EXPECT_EQ(solution.get_primal_solution().size(), n);
  EXPECT_EQ(solution.get_reduced_cost().size(), n);
  EXPECT_EQ(solution.get_dual_solution().size(), m);
}

// The LP of our comment on cuopt issue #2430: the objective was right, but Papilo's postsolve read
// the slack columns too and returned x = 4 or 5.5
TEST_P(crossover_solution_size, issue_2430_point_is_the_vertex)
{
  const auto [method, presolver] = GetParam();
  const auto problem             = io::read_lp_from_string<int, double>(R"(
Minimize
 obj: 1 x + 2 y
Subject To
 c1: x + y >= 3
 c2: x + 3 y >= 4
 c3: 2 x + y <= 10
Bounds
 0 <= x <= 100
 0 <= y <= 100
End
)");
  const raft::handle_t handle{};
  auto settings       = pdlp_solver_settings_t<int, double>{};
  settings.method     = method;
  settings.crossover  = true;
  settings.presolver  = presolver;
  const auto solution = solve_lp(&handle, problem, settings);
  ASSERT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  const auto x = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  ASSERT_EQ(x.size(), 2);
  EXPECT_NEAR(x[0], 2.5, 1e-6);
  EXPECT_NEAR(x[1], 0.5, 1e-6);
}

INSTANTIATE_TEST_SUITE_P(pdlp_crossover,
                         crossover_solution_size,
                         ::testing::Values(std::pair{method_t::PDLP, presolver_t::None},
                                           std::pair{method_t::PDLP, presolver_t::Papilo},
                                           std::pair{method_t::PDLP, presolver_t::PSLP},
                                           std::pair{method_t::Barrier, presolver_t::None},
                                           std::pair{method_t::Concurrent, presolver_t::None}));

}  // namespace cuopt::mathematical_optimization::test
