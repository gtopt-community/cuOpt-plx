/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Columns with equal bounds have no interior: the barrier must not see them. Their two bound
// multipliers grew without limit until the rounding of the dual residual exceeded its tolerance.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/row_type_form.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <dual_simplex/presolve.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

// min 2 a + 3 b + 5 f + 7 g - h  with f = 4, g = 0, h = -2.5 fixed
//   r0:  a + b + f     >= 10
//   r1:  a - b + g + h  = 0.5
//   r2:  f + 2 h        = -1    fixed columns only
//   0 <= a <= 20, b >= 0
// Optimum: a = 4.5, b = 1.5
struct example_t {
  std::vector<double> values{1, 1, 1, 1, -1, 1, 1, 1, 2};
  std::vector<int> columns{0, 1, 2, 0, 1, 3, 4, 2, 4};
  std::vector<int> offsets{0, 3, 7, 9};
  std::vector<double> row_lower{10, 0.5, -1};
  std::vector<double> row_upper{k_inf, 0.5, -1};
  std::vector<double> cost{2, 3, 5, 7, -1};
  std::vector<double> lower{0, 0, 4, 0, -2.5};
  std::vector<double> upper{20, k_inf, 4, 0, -2.5};
  std::vector<double> x{4.5, 1.5, 4, 0, -2.5};

  io::mps_data_model_t<int, double> model() const
  {
    io::mps_data_model_t<int, double> m;
    m.set_csr_constraint_matrix(values, columns, offsets);
    m.set_constraint_lower_bounds(row_lower);
    m.set_constraint_upper_bounds(row_upper);
    m.set_objective_coefficients(cost);
    m.set_variable_lower_bounds(lower);
    m.set_variable_upper_bounds(upper);
    return m;
  }

  // The same rows as equalities, with a slack column for r0
  lp_problem_t<int, double> equality_form(const raft::handle_t& handle) const
  {
    csr_matrix_t<int, double> rows(3, 6, 10);
    rows.row_start = {0, 4, 8, 10};
    rows.j         = {0, 1, 2, 5, 0, 1, 3, 4, 2, 4};
    rows.x         = {1, 1, 1, -1, 1, -1, 1, 1, 1, 2};
    lp_problem_t<int, double> lp(&handle, 3, 6, 10);
    rows.to_compressed_col(lp.A);
    lp.rhs       = {10, 0.5, -1};
    lp.objective = {2, 3, 5, 7, -1, 0};
    lp.lower     = {0, 0, 4, 0, -2.5, 0};
    lp.upper     = {20, k_inf, 4, 0, -2.5, k_inf};
    return lp;
  }
};

simplex_solver_settings_t<int, double> barrier_presolve_settings()
{
  simplex_solver_settings_t<int, double> settings;
  settings.barrier          = true;
  settings.barrier_presolve = true;
  return settings;
}

}  // namespace

TEST(barrier_fixed_variables, presolve_takes_them_out_and_the_undo_restores_them)
{
  const raft::handle_t handle{};
  const auto original = example_t{}.equality_form(handle);
  const auto settings = barrier_presolve_settings();
  lp_problem_t<int, double> presolved(&handle, 1, 1, 1);
  presolve_info_t<int, double> info;
  ASSERT_EQ(presolve(original, settings, presolved, info), 0);
  EXPECT_EQ(presolved.num_cols, 3);
  EXPECT_EQ(presolved.num_rows, 2);
  EXPECT_EQ(info.fixed_variables, (std::vector<int>{2, 3, 4}));
  for (int j = 0; j < presolved.num_cols; ++j) {
    EXPECT_LT(presolved.lower[j], presolved.upper[j]);
  }

  const std::vector<double> y{2.5, -0.5};
  std::vector<double> x(6), full_y(3), z(6);
  uncrush_solution<int, double>(
    info, settings, original, {4.5, 1.5, 0.0}, y, {0.0, 0.0, 2.5}, x, full_y, z);
  EXPECT_EQ(x, (std::vector<double>{4.5, 1.5, 4, 0, -2.5, 0}));
  EXPECT_EQ(full_y, (std::vector<double>{2.5, -0.5, 0}));
  // z = c - A'y for the fixed columns
  EXPECT_EQ(z, (std::vector<double>{0, 0, 2.5, 7.5, -0.5, 2.5}));
}

// Fixed columns only, with a right-hand side that their values miss
TEST(barrier_fixed_variables, a_row_of_fixed_columns_that_cannot_hold_is_infeasible)
{
  const raft::handle_t handle{};
  auto original       = example_t{}.equality_form(handle);
  const auto settings = barrier_presolve_settings();
  for (const double violation : {1e-13, 1e-2}) {
    original.rhs[2] = -1 + violation;
    lp_problem_t<int, double> presolved(&handle, 1, 1, 1);
    presolve_info_t<int, double> info;
    EXPECT_EQ(presolve(original, settings, presolved, info), violation > 1e-6 ? -1 : 0)
      << violation;
  }
}

// A narrow range is a choice, not a fixed value
TEST(barrier_fixed_variables, a_narrow_range_stays)
{
  const raft::handle_t handle{};
  auto original       = example_t{}.equality_form(handle);
  const auto settings = barrier_presolve_settings();
  original.upper[2]   = 4 + 1e-7;
  original.upper[3]   = 1e-7;
  lp_problem_t<int, double> presolved(&handle, 1, 1, 1);
  presolve_info_t<int, double> info;
  ASSERT_EQ(presolve(original, settings, presolved, info), 0);
  EXPECT_EQ(info.fixed_variables, (std::vector<int>{4}));
}

TEST(barrier_fixed_variables, the_switch_keeps_them)
{
  const raft::handle_t handle{};
  const auto original                     = example_t{}.equality_form(handle);
  auto settings                           = barrier_presolve_settings();
  settings.barrier_remove_fixed_variables = false;
  lp_problem_t<int, double> presolved(&handle, 1, 1, 1);
  presolve_info_t<int, double> info;
  ASSERT_EQ(presolve(original, settings, presolved, info), 0);
  EXPECT_EQ(presolved.num_cols, 6);
  EXPECT_TRUE(info.fixed_variables.empty());
}

class barrier_fixed_variables_solve : public ::testing::TestWithParam<bool> {};

TEST_P(barrier_fixed_variables_solve, solution_meets_the_optimality_conditions)
{
  const example_t lp;
  const raft::handle_t handle{};
  const auto model =
    GetParam() ? cuopt::mathematical_optimization::test::with_row_types(lp.model()) : lp.model();
  auto settings      = pdlp_solver_settings_t<int, double>{};
  settings.method    = method_t::Barrier;
  settings.crossover = false;
  settings.presolver = presolver_t::None;
  auto solution      = solve_lp(&handle, model, settings);
  ASSERT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  const auto x             = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  const auto y             = cuopt::host_copy(solution.get_dual_solution(), handle.get_stream());
  const auto z             = cuopt::host_copy(solution.get_reduced_cost(), handle.get_stream());
  std::vector<double> dual = lp.cost;
  for (int i = 0; i < 3; ++i) {
    for (int p = lp.offsets[i]; p < lp.offsets[i + 1]; ++p) {
      dual[lp.columns[p]] -= lp.values[p] * y[i];
    }
  }
  for (std::size_t j = 0; j < x.size(); ++j) {
    EXPECT_NEAR(x[j], lp.x[j], 1e-5) << "column " << j;
    EXPECT_NEAR(z[j], dual[j], 1e-6) << "column " << j;
  }
  EXPECT_NEAR(
    solution.get_additional_termination_information().primal_objective, 9 + 4.5 + 20 + 2.5, 1e-5);
}

INSTANTIATE_TEST_SUITE_P(forms, barrier_fixed_variables_solve, ::testing::Bool());

}  // namespace cuopt::mathematical_optimization::simplex::test
