/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/cuopt_c.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/row_type_form.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <tuple>
#include <vector>

// A row that lets an integer column z be 0 only by a rounding error: M z >= 7 needs z >= 7 / M, so
// z = 1. If 7 / M is below the tolerance of presolve, this bound was rounded to 0 and the row was
// removed. Then z = 0 was reported, although it breaks the row by 7 (NVIDIA/cuopt #2382).
namespace cuopt::mathematical_optimization::test {

namespace {

constexpr double k_inf   = std::numeric_limits<double>::infinity();
constexpr double k_small = 7;

enum class shape_t {
  single_column,  // M z >= 7
  big_m           // y <= M z with y fixed to 7
};

struct model_t {
  std::vector<double> values;
  std::vector<int> columns;
  std::vector<int> offsets;
  std::vector<double> row_lower;
  std::vector<double> row_upper;
  std::vector<double> cost;
  std::vector<double> lower;
  std::vector<double> upper;
  std::vector<char> types;
};

// The best z is `sign`, and the objective is then 1 (minimize) or -1 (maximize).
//   sign: the integer column is z in [0, z_max], or its negative in [-z_max, 0]
//   negated_row: the row is multiplied by -1, so that it has an upper side
model_t tiny_bound(
  shape_t shape, double big, double z_max, int sign, bool negated_row, bool maximize)
{
  model_t m;
  const double row = negated_row ? -1 : 1;
  m.values         = {row * sign * big};
  m.columns        = {0};
  m.offsets        = {0, 1};
  double side      = k_small;
  m.cost           = {maximize ? -1.0 * sign : 1.0 * sign};
  m.lower          = {sign > 0 ? 0 : -z_max};
  m.upper          = {sign > 0 ? z_max : 0};
  m.types          = {'I'};
  if (shape == shape_t::big_m) {
    m.values.push_back(-row);
    m.columns.push_back(1);
    m.offsets = {0, 2};
    m.cost.push_back(0);
    m.lower.push_back(k_small);
    m.upper.push_back(k_small);
    m.types.push_back('C');
    side = 0;
  }
  m.row_lower = {negated_row ? -k_inf : side};
  m.row_upper = {negated_row ? -side : k_inf};
  return m;
}

// Shape, M, largest z, sign of z, row multiplied by -1, maximize
using case_t = std::tuple<shape_t, double, double, int, bool, bool>;

class small_implied_bound : public testing::TestWithParam<case_t> {};

}  // namespace

TEST_P(small_implied_bound, keeps_the_row)
{
  const auto [shape, big, z_max, sign, negated_row, maximize] = GetParam();
  const auto m = tiny_bound(shape, big, z_max, sign, negated_row, maximize);
  io::mps_data_model_t<int, double> model;
  model.set_maximize(maximize);
  model.set_csr_constraint_matrix(m.values, m.columns, m.offsets);
  model.set_constraint_lower_bounds(m.row_lower);
  model.set_constraint_upper_bounds(m.row_upper);
  model.set_objective_coefficients(m.cost);
  model.set_variable_lower_bounds(m.lower);
  model.set_variable_upper_bounds(m.upper);
  model.set_variable_types(m.types);

  const raft::handle_t handle{};
  for (const bool row_types : {false, true}) {
    SCOPED_TRACE(row_types ? "rows by type" : "rows by two sides");
    mip_solver_settings_t<int, double> settings;
    settings.time_limit = 20;
    const auto solution = solve_mip(&handle, row_types ? with_row_types(model) : model, settings);
    EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal)
      << solution.get_termination_status_string();
    const auto x = cuopt::host_copy(solution.get_solution(), handle.get_stream());
    EXPECT_EQ(x.size(), m.cost.size());
    if (x.size() != m.cost.size()) { continue; }  // the other form of the rows is tested too
    EXPECT_NEAR(x[0], sign, 1e-9);
    EXPECT_NEAR(solution.get_objective_value(), maximize ? -1 : 1, 1e-9);
    EXPECT_NEAR(solution.get_solution_bound(), maximize ? -1 : 1, 1e-6);
  }
}

// The first M is above the tolerance and was right before; it guards against rounding too much.
INSTANTIATE_TEST_SUITE_P(presolve,
                         small_implied_bound,
                         testing::Combine(testing::Values(shape_t::single_column, shape_t::big_m),
                                          testing::Values(1e3, 1e6, 1e8),
                                          testing::Values(1.0, 4.0),
                                          testing::Values(1, -1),
                                          testing::Bool(),
                                          testing::Bool()));

// The same through the C API, with rows by type and right side and rows by two sides
class small_implied_bound_c_api : public testing::TestWithParam<case_t> {};

TEST_P(small_implied_bound_c_api, keeps_the_row)
{
  const auto [shape, big, z_max, sign, negated_row, maximize] = GetParam();
  const auto m        = tiny_bound(shape, big, z_max, sign, negated_row, maximize);
  const int n         = m.cost.size();
  const int sense     = maximize ? CUOPT_MAXIMIZE : CUOPT_MINIMIZE;
  const char row_type = negated_row ? CUOPT_LESS_THAN : CUOPT_GREATER_THAN;
  const double rhs    = negated_row ? m.row_upper[0] : m.row_lower[0];
  for (const bool row_types : {false, true}) {
    SCOPED_TRACE(row_types ? "rows by type" : "rows by two sides");
    cuOptOptimizationProblem problem = nullptr;
    cuOptSolverSettings settings     = nullptr;
    cuOptSolution solution           = nullptr;
    const int created                = row_types ? cuOptCreateProblem(1,
                                                                      n,
                                                                      sense,
                                                                      0.0,
                                                                      m.cost.data(),
                                                                      m.offsets.data(),
                                                                      m.columns.data(),
                                                                      m.values.data(),
                                                                      &row_type,
                                                                      &rhs,
                                                                      m.lower.data(),
                                                                      m.upper.data(),
                                                                      m.types.data(),
                                                                      &problem)
                                                 : cuOptCreateRangedProblem(1,
                                                                            n,
                                                                            sense,
                                                                            0.0,
                                                                            m.cost.data(),
                                                                            m.offsets.data(),
                                                                            m.columns.data(),
                                                                            m.values.data(),
                                                                            m.row_lower.data(),
                                                                            m.row_upper.data(),
                                                                            m.lower.data(),
                                                                            m.upper.data(),
                                                                            m.types.data(),
                                                                            &problem);
    ASSERT_EQ(created, CUOPT_SUCCESS);
    ASSERT_EQ(cuOptCreateSolverSettings(&settings), CUOPT_SUCCESS);
    EXPECT_EQ(cuOptSetFloatParameter(settings, CUOPT_TIME_LIMIT, 20), CUOPT_SUCCESS);
    EXPECT_EQ(cuOptSolve(problem, settings, &solution), CUOPT_SUCCESS);
    int status       = -1;
    double objective = 0;
    std::vector<double> x(n, 0);
    EXPECT_EQ(cuOptGetTerminationStatus(solution, &status), CUOPT_SUCCESS);
    EXPECT_EQ(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
    EXPECT_EQ(cuOptGetObjectiveValue(solution, &objective), CUOPT_SUCCESS);
    EXPECT_NEAR(objective, maximize ? -1 : 1, 1e-9);
    EXPECT_EQ(cuOptGetPrimalSolution(solution, x.data()), CUOPT_SUCCESS);
    EXPECT_NEAR(x[0], sign, 1e-9);
    cuOptDestroySolution(&solution);
    cuOptDestroySolverSettings(&settings);
    cuOptDestroyProblem(&problem);
  }
}

INSTANTIATE_TEST_SUITE_P(presolve,
                         small_implied_bound_c_api,
                         testing::Combine(testing::Values(shape_t::single_column, shape_t::big_m),
                                          testing::Values(1e6),
                                          testing::Values(1.0, 4.0),
                                          testing::Values(1, -1),
                                          testing::Bool(),
                                          testing::Bool()));

}  // namespace cuopt::mathematical_optimization::test
