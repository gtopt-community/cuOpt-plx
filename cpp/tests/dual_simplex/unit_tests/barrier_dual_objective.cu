/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The dual objective and the gap of a barrier solve are those of the returned duals. They were
// copies: the dual objective was the primal one and the gap always 0 (cuopt issue #2318).

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/row_type_form.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr int n_rows      = 12;
constexpr int n_columns   = 20;
constexpr double constant = 1000.0;
constexpr double k_inf    = std::numeric_limits<double>::infinity();

// min c'x + 1000, A x >= b, x >= 0 with positive data, or max -c'x + 1000. The dual objective is
// b'y + 1000 in both cases, with the sign that the duals of a maximization have.
io::mps_data_model_t<int, double> covering_lp(bool maximize)
{
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> value(1.0, 9.0);
  std::vector<double> values, cost, rhs;
  std::vector<int> columns, offsets{0};
  for (int i = 0; i < n_rows; ++i) {
    for (int j = 0; j < n_columns; ++j) {
      if ((3 * i + j) % 4 == 0) { continue; }
      columns.push_back(j);
      values.push_back(value(gen));
    }
    offsets.push_back(static_cast<int>(columns.size()));
    rhs.push_back(10.0 * value(gen));
  }
  for (int j = 0; j < n_columns; ++j) {
    cost.push_back(maximize ? -value(gen) : value(gen));
  }
  io::mps_data_model_t<int, double> model;
  model.set_maximize(maximize);
  model.set_csr_constraint_matrix(values, columns, offsets);
  model.set_constraint_lower_bounds(rhs);
  model.set_constraint_upper_bounds(std::vector<double>(n_rows, k_inf));
  model.set_objective_coefficients(cost);
  model.set_objective_offset(constant);
  model.set_variable_lower_bounds(std::vector<double>(n_columns, 0.0));
  model.set_variable_upper_bounds(std::vector<double>(n_columns, k_inf));
  return model;
}

double dot(const std::vector<double>& a, const std::vector<double>& b)
{
  double sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

}  // namespace

// Maximize, barrier solves the dual, rows given by type and right side
class barrier_dual_objective : public ::testing::TestWithParam<std::tuple<bool, bool, bool>> {};

TEST_P(barrier_dual_objective, objectives_and_gap_are_those_of_the_solution)
{
  const auto [maximize, dualize, row_types] = GetParam();
  const auto model                          = covering_lp(maximize);
  auto form = row_types ? cuopt::mathematical_optimization::test::with_row_types(model) : model;
  form.set_objective_offset(constant);
  const raft::handle_t handle{};
  auto settings      = pdlp_solver_settings_t<int, double>{};
  settings.method    = method_t::Barrier;
  settings.crossover = false;
  settings.presolver = presolver_t::None;
  settings.dualize   = dualize ? 1 : 0;
  // Stop early, so that the two objectives differ by more than roundoff
  settings.barrier_feasibility_tolerance     = 1e-4;
  settings.barrier_complementarity_tolerance = 1e-4;
  settings.barrier_objective_gap_tolerance   = 1e-3;
  const auto solution                        = solve_lp(&handle, form, settings);
  ASSERT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  const auto& info    = solution.get_additional_termination_information();
  const auto x        = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  const auto y        = cuopt::host_copy(solution.get_dual_solution(), handle.get_stream());
  const double primal = dot(model.get_objective_coefficients(), x) + constant;
  const double dual   = dot(model.get_constraint_lower_bounds(), y) + constant;
  EXPECT_NEAR(info.primal_objective, primal, 1e-9 * std::abs(primal));
  EXPECT_NEAR(info.dual_objective, dual, 1e-9 * std::abs(dual));
  EXPECT_GT(info.gap, 0.0);
  EXPECT_DOUBLE_EQ(info.gap, std::abs(info.primal_objective - info.dual_objective));
  EXPECT_DOUBLE_EQ(
    info.relative_gap,
    info.gap / (1.0 + std::abs(info.primal_objective) + std::abs(info.dual_objective)));
  EXPECT_LT(info.relative_gap, 1e-3);
}

INSTANTIATE_TEST_SUITE_P(forms,
                         barrier_dual_objective,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

// A vertex has no gap: crossover replaces the point, so the dual value of the barrier must go
TEST(barrier_dual_objective_vertex, crossover_has_equal_objectives)
{
  const raft::handle_t handle{};
  for (const auto method : {method_t::Barrier, method_t::PDLP}) {
    auto settings       = pdlp_solver_settings_t<int, double>{};
    settings.method     = method;
    settings.crossover  = true;
    settings.presolver  = presolver_t::None;
    const auto solution = solve_lp(&handle, covering_lp(false), settings);
    ASSERT_EQ(static_cast<int>(solution.get_termination_status()),
              CUOPT_TERMINATION_STATUS_OPTIMAL);
    const auto& info = solution.get_additional_termination_information();
    EXPECT_EQ(info.dual_objective, info.primal_objective);
    EXPECT_EQ(info.gap, 0.0);
    EXPECT_EQ(info.relative_gap, 0.0);
  }
}

}  // namespace cuopt::mathematical_optimization::simplex::test
