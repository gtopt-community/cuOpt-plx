/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Systems on which cuDSS before 0.8 has known issues: the AMD ordering of tiny and of diagonal
// matrices, and the deterministic solves of a symmetric matrix that is not declared definite.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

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

// min c'x, Ax = b, x >= 0, built from a strictly complementary pair, so the optimum is known
struct known_lp_t {
  std::vector<double> values;
  std::vector<int> columns;
  std::vector<int> offsets{0};
  std::vector<double> rhs;
  std::vector<double> cost;
  double objective{0};

  known_lp_t(int rows, int cols, double density, bool diagonal)
  {
    std::mt19937_64 generator(7919u * rows + cols);
    const auto draw = [&generator] {
      return static_cast<double>(generator() % 1000003u) / 1000003.0;
    };
    std::vector<double> x(cols), z(cols), y(rows);
    // The first `rows` columns are basic
    for (int j = 0; j < cols; ++j) {
      (j < rows ? x : z)[j] = 1.0 + draw();
    }
    for (auto& value : y) {
      value = draw() - 0.5;
    }
    cost = z;
    for (int i = 0; i < rows; ++i) {
      double activity = 0;
      for (int j = 0; j < cols; ++j) {
        const bool on_diagonal = j % rows == i;
        if (!on_diagonal && (diagonal || draw() >= density)) { continue; }
        const double value = on_diagonal ? 2.0 + draw() : draw() - 0.5;
        values.push_back(value);
        columns.push_back(j);
        activity += value * x[j];
        cost[j] += value * y[i];
      }
      offsets.push_back(static_cast<int>(values.size()));
      rhs.push_back(activity);
    }
    for (int j = 0; j < cols; ++j) {
      objective += cost[j] * x[j];
    }
  }

  io::mps_data_model_t<int, double> model() const
  {
    io::mps_data_model_t<int, double> m;
    m.set_csr_constraint_matrix(values, columns, offsets);
    m.set_constraint_lower_bounds(rhs);
    m.set_constraint_upper_bounds(rhs);
    m.set_objective_coefficients(cost);
    m.set_variable_lower_bounds(std::vector<double>(cost.size(), 0.0));
    m.set_variable_upper_bounds(
      std::vector<double>(cost.size(), std::numeric_limits<double>::infinity()));
    return m;
  }
};

pdlp_solver_settings_t<int, double> barrier_settings(int augmented, int ordering)
{
  pdlp_solver_settings_t<int, double> settings{};
  settings.method    = method_t::Barrier;
  settings.crossover = false;
  settings.presolver = presolver_t::None;
  settings.augmented = augmented;
  settings.ordering  = ordering;
  return settings;
}

}  // namespace

// rows, augmented system, ordering (1: AMD), diagonal A D A'
class barrier_tiny_system
  : public ::testing::TestWithParam<std::tuple<int, int, int, bool>> {};

TEST_P(barrier_tiny_system, reaches_the_known_optimum)
{
  const auto [rows, augmented, ordering, diagonal] = GetParam();
  const known_lp_t lp(rows, 2 * rows + 1, 1.0, diagonal);
  const raft::handle_t handle{};
  auto solution = solve_lp(&handle, lp.model(), barrier_settings(augmented, ordering));
  ASSERT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_NEAR(solution.get_objective_value(), lp.objective, 1e-5 * (1 + std::abs(lp.objective)));
}

INSTANTIATE_TEST_SUITE_P(barrier_cudss,
                         barrier_tiny_system,
                         ::testing::Combine(::testing::Values(1, 2, 3, 4, 5, 40),
                                            ::testing::Values(0, 1),
                                            ::testing::Values(-1, 0, 1),
                                            ::testing::Bool()));

class barrier_deterministic : public ::testing::TestWithParam<int> {};

TEST_P(barrier_deterministic, two_solves_are_equal_bit_by_bit)
{
  const known_lp_t lp(400, 1200, 0.01, false);
  auto settings                = barrier_settings(GetParam(), -1);
  settings.cudss_deterministic = true;
  std::vector<double> x, y;
  for (int run = 0; run < 3; ++run) {
    const raft::handle_t handle{};
    auto solution = solve_lp(&handle, lp.model(), settings);
    ASSERT_EQ(static_cast<int>(solution.get_termination_status()),
              CUOPT_TERMINATION_STATUS_OPTIMAL);
    EXPECT_NEAR(solution.get_objective_value(), lp.objective, 1e-5 * (1 + std::abs(lp.objective)));
    const auto primal = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
    const auto dual   = cuopt::host_copy(solution.get_dual_solution(), handle.get_stream());
    if (run == 0) {
      x = primal;
      y = dual;
    } else {
      EXPECT_EQ(x, primal) << "run " << run;
      EXPECT_EQ(y, dual) << "run " << run;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(barrier_cudss, barrier_deterministic, ::testing::Values(0, 1));

}  // namespace cuopt::mathematical_optimization::simplex::test
