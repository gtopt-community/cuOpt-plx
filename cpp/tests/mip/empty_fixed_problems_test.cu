/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "../linear_programming/utilities/pdlp_test_utilities.cuh"
#include "mip_utils.cuh"

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <mip_heuristics/presolve/trivial_presolve.cuh>
#include <mip_heuristics/relaxed_lp/relaxed_lp.cuh>
#include <pdlp/pdlp.cuh>
#include <pdlp/utilities/problem_checking.cuh>
#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/error.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <thrust/count.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::test {

TEST(mip_solve, fixed_problem_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/fixed-problem.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 65, 1e-5);
}

TEST(mip_solve, fixed_problem_infeasible_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/fixed-problem-infeas.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
}
// Papilo proves this infeasible while the early heuristics may still be queued; the hang this
// guards against is a race, so solve repeatedly.
TEST(mip_solve, presolve_infeasible_repeated_solves)
{
  for (int i = 0; i < 100; ++i) {
    auto [termination_status, obj_val, lb] = test_mps_file("mip/presolve-infeasible-small.mps");
    ASSERT_EQ(termination_status, mip_termination_status_t::Infeasible) << "solve " << i;
  }
}

TEST(mip_solve, empty_problem_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/empty-problem-obj.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 81, 1e-5);
}

TEST(mip_solve, empty_problem_with_objective_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/empty-problem-objective-vars.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, -2, 1e-5);
}

TEST(mip_solve, empty_max_problem_with_objective_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/empty-max-problem-objective-vars.mps");
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 11, 1e-5);
}

struct fully_presolved_mip_case_t {
  bool decimal_offset;
  bool deterministic;
  const char* name;
};

class FullyPresolvedMipTest : public testing::TestWithParam<fully_presolved_mip_case_t> {};

TEST_P(FullyPresolvedMipTest, RecoversAssignmentAndBound)
{
  const auto& params = GetParam();
  const raft::handle_t handle{};
  io::mps_data_model_t<int, double> problem;

  // Pick one column in each of two rows, with at most one pick per column.
  const std::vector<int> indices{0, 1, 2, 3, 4, 5, 0, 3, 1, 4, 2, 5};
  const std::vector<int> offsets{0, 3, 6, 8, 10, 12};
  problem.set_csr_constraint_matrix(std::vector<double>(indices.size(), 1.0), indices, offsets);
  problem.set_row_types(std::vector<char>{'E', 'E', 'L', 'L', 'L'});
  problem.set_constraint_bounds(std::vector<double>(5, 1.0));
  problem.set_maximize(true);

  std::vector<double> lower_bounds(6, 0.0);
  std::vector<double> expected_assignment{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  double expected_objective = 2.0;
  if (params.decimal_offset) {
    // Keep the fixed variable so postsolve has to reconstruct the decimal objective.
    lower_bounds.push_back(1.0);
    expected_assignment.push_back(1.0);
    problem.set_objective_coefficients(std::vector<double>{0.3, 0.0, 0.0, 0.0, 0.6, 0.0, 0.7});
    problem.set_objective_offset(-0.1);
    expected_objective = 1.5;
  } else {
    problem.set_objective_coefficients(std::vector<double>{1.0, 0.0, 0.0, 0.0, 1.0, 0.0});
  }
  problem.set_variable_lower_bounds(lower_bounds);
  problem.set_variable_upper_bounds(std::vector<double>(lower_bounds.size(), 1.0));
  problem.set_variable_types(std::vector<char>(lower_bounds.size(), 'I'));

  mip_solver_settings_t<int, double> settings;
  if (params.deterministic) { settings.determinism_mode = CUOPT_MODE_DETERMINISTIC; }
  const auto solution = solve_mip(&handle, problem, settings);

  const auto& error = solution.get_error_status();
  ASSERT_EQ(error.get_error_type(), cuopt::error_type_t::Success) << error.what();
  EXPECT_EQ(cuopt::host_copy(solution.get_solution(), handle.get_stream()), expected_assignment);
  EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal);
  EXPECT_NEAR(solution.get_objective_value(), expected_objective, 1e-12);
  EXPECT_EQ(solution.get_solution_bound(), solution.get_objective_value());
  EXPECT_EQ(solution.get_mip_gap(), 0.0);
}

INSTANTIATE_TEST_SUITE_P(Presolve,
                         FullyPresolvedMipTest,
                         testing::Values(fully_presolved_mip_case_t{false, false, "IntegerDefault"},
                                         fully_presolved_mip_case_t{
                                           false, true, "IntegerDeterministic"},
                                         fully_presolved_mip_case_t{true, true, "DecimalOffset"}),
                         [](const auto& info) { return info.param.name; });

TEST(mip_solve, mip_presolved_to_lp)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/mip-presolved-to-lp.mps", 5, false);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 0, 1e-5);
}

// The integer column is fixed by its row, and a transport problem of 8 sources and 8 sinks is left.
// Its optimum is the exact bound of the MIP.
TEST(mip_solve, bound_of_a_mip_presolved_to_an_lp)
{
  constexpr int k = 8;
  std::vector<double> values;
  std::vector<int> columns;
  std::vector<int> offsets{0};
  std::vector<double> row_lower;
  std::vector<double> row_upper;
  constexpr double inf = std::numeric_limits<double>::infinity();
  for (int i = 0; i < k; ++i) {  // each source gives at most 10 + i
    for (int j = 0; j < k; ++j) {
      columns.push_back(i * k + j);
      values.push_back(1);
    }
    offsets.push_back(columns.size());
    row_lower.push_back(-inf);
    row_upper.push_back(10 + i);
  }
  for (int j = 0; j < k; ++j) {  // each sink needs 5 + j, and more for z
    for (int i = 0; i < k; ++i) {
      columns.push_back(i * k + j);
      values.push_back(1);
    }
    columns.push_back(k * k);
    values.push_back(-1);
    offsets.push_back(columns.size());
    row_lower.push_back(5 + j);
    row_upper.push_back(inf);
  }
  columns.push_back(k * k);
  values.push_back(2);
  offsets.push_back(columns.size());
  row_lower.push_back(1);  // 2 z >= 1 with z <= 1, so z = 1
  row_upper.push_back(inf);

  const raft::handle_t handle{};
  for (const bool maximize : {false, true}) {
    std::vector<double> cost;
    for (int p = 0; p < k * k; ++p) {
      cost.push_back((maximize ? -1 : 1) * (1 + (p * 37) % 23 + 0.1 * ((p * 11) % 7)));
    }
    cost.push_back(maximize ? -3 : 3);
    io::mps_data_model_t<int, double> problem;
    problem.set_maximize(maximize);
    problem.set_csr_constraint_matrix(values, columns, offsets);
    problem.set_constraint_lower_bounds(row_lower);
    problem.set_constraint_upper_bounds(row_upper);
    problem.set_objective_coefficients(cost);
    problem.set_variable_lower_bounds(std::vector<double>(k * k + 1, 0.0));
    std::vector<double> upper(k * k + 1, 9.0);
    upper.back() = 1;
    problem.set_variable_upper_bounds(upper);
    const auto relaxation = solve_lp(&handle, problem, pdlp_solver_settings_t<int, double>{});
    std::vector<char> types(k * k, 'C');
    types.push_back('I');
    problem.set_variable_types(types);
    mip_solver_settings_t<int, double> settings;
    settings.time_limit = 20;
    const auto solution = solve_mip(&handle, problem, settings);

    EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal)
      << solution.get_termination_status_string();
    const double objective = solution.get_objective_value();
    EXPECT_NEAR(solution.get_solution_bound(), objective, 1e-4 * std::abs(objective));
    // The relaxation is not worse than the MIP
    const double relaxed = relaxation.get_objective_value();
    EXPECT_LE(maximize ? objective - relaxed : relaxed - objective, 1e-4 * std::abs(objective));
  }
}

}  // namespace cuopt::mathematical_optimization::test
