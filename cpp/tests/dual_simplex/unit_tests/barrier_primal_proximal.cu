/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The two causes of a late breakdown of barrier, each on a public LP that fails without its cure,
// and columns that must grow far beyond the right-hand side: the proximal term of the search
// direction must not hold them back.

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <utilities/common_utils.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

// min x0 + x1 + x2 + x3  with  x0 >= 1, 0.001 x_(k + 1) = x_k: x = (1, 1e3, 1e6, 1e9)
TEST(barrier_primal_proximal, columns_much_larger_than_the_right_hand_side)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(std::vector<double>{1, -1, 0.001, -1, 0.001, -1, 0.001},
                                  std::vector<int>{0, 0, 1, 1, 2, 2, 3},
                                  std::vector<int>{0, 1, 3, 5, 7});
  model.set_constraint_lower_bounds(std::vector<double>{1, 0, 0, 0});
  model.set_constraint_upper_bounds(std::vector<double>{inf, 0, 0, 0});
  model.set_objective_coefficients(std::vector<double>{1, 1, 1, 1});
  model.set_variable_lower_bounds(std::vector<double>(4, 0.0));
  model.set_variable_upper_bounds(std::vector<double>(4, inf));
  for (const double relative : {1e-10, 1e-8}) {
    const raft::handle_t handle{};
    auto settings                    = pdlp_solver_settings_t<int, double>{};
    settings.method                  = method_t::Barrier;
    settings.crossover               = false;
    settings.presolver               = presolver_t::None;
    settings.log_to_console          = false;
    settings.iteration_limit         = 100;
    settings.barrier_primal_proximal = relative;
    auto solution                    = solve_lp(&handle, model, settings);
    ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal) << relative;
    EXPECT_NEAR(solution.get_objective_value(), 1001001001.0, 1e3) << relative;
  }
}

namespace {

struct logged_solve_t {
  pdlp_termination_status_t status;
  double objective;
  std::string log;
};

// The LP relaxation, by barrier alone. The log tells a solve that has the requested precision from
// one that ends with the relaxed tolerances, which is Optimal too.
logged_solve_t solve_relaxation(const std::string& file,
                                pdlp_solver_settings_t<int, double> settings)
{
  const auto log_file = std::filesystem::path(testing::TempDir()) / "barrier_relaxation.log";
  auto model = io::read_mps<int, double>(cuopt::test::get_rapids_dataset_root_dir() + file, false);
  model.set_variable_types(std::vector<char>(model.get_n_variables(), 'C'));
  const raft::handle_t handle{};
  settings.method         = method_t::Barrier;
  settings.crossover      = false;
  settings.presolver      = presolver_t::None;
  settings.log_file       = log_file.string();
  settings.log_to_console = false;
  const auto solution     = solve_lp(&handle, model, settings);
  std::ifstream stream(log_file);
  std::string log{std::istreambuf_iterator<char>(stream), {}};
  std::filesystem::remove(log_file);
  return {solution.get_termination_status(), solution.get_objective_value(), std::move(log)};
}

void expect_requested_precision_in_one_solve(const logged_solve_t& result)
{
  EXPECT_EQ(result.status, pdlp_termination_status_t::Optimal);
  EXPECT_NE(result.log.find("Stopping criterion met: requested precision"), std::string::npos)
    << result.log;
  EXPECT_EQ(result.log.find("solving once more"), std::string::npos) << result.log;
}

}  // namespace

struct late_breakdown_t {
  std::string file;
  double objective;  // of the LP relaxation
};
class barrier_late_breakdown : public ::testing::TestWithParam<late_breakdown_t> {};

// sct2 has 1868 columns with equal bounds: with them the solve does not reach the precision.
// swath1 does not reach it without the proximal term.
TEST_P(barrier_late_breakdown, relaxation_is_solved)
{
  auto settings                                 = pdlp_solver_settings_t<int, double>{};
  settings.tolerances.absolute_primal_tolerance = 1e-6;
  settings.tolerances.absolute_dual_tolerance   = 1e-9;
  settings.tolerances.relative_gap_tolerance    = 1e-6;
  const auto result                             = solve_relaxation(GetParam().file, settings);
  expect_requested_precision_in_one_solve(result);
  EXPECT_NEAR(result.objective, GetParam().objective, 1e-3);
}

INSTANTIATE_TEST_SUITE_P(public_lps,
                         barrier_late_breakdown,
                         ::testing::Values(late_breakdown_t{"/mip/sct2.mps", -231.11696},
                                           late_breakdown_t{"/mip/swath1.mps", 334.49686}));

// rocI-4-11 has 220 dependent rows. A starting point from the shifted factor of A A' was useless:
// the solve ended in a numerical error, and a second one without the shift had to follow.
TEST(barrier_starting_point, dependent_rows_need_no_second_solve)
{
  const auto result = solve_relaxation("/mip/rocI-4-11.mps", {});
  expect_requested_precision_in_one_solve(result);
  EXPECT_NEAR(result.objective, -1.11110866e7, 200);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
